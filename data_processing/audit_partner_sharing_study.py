"""Audit completeness and provenance of a generated partner-sharing study."""
import argparse
import hashlib
import json
import shutil
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STAGES = ['01_independent_xt', '02_partner_identity_sharing', '03_descriptor_sharing', '04_liquidus_evaluation']
HOLDOUT = 'tetramethylammonium chloride + tetrapropylammonium chloride'


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.links.extend(value for key, value in attrs if key == 'href')


def audit(root):
    checks, failures, stage_counts = [], [], []
    def require(condition, label):
        checks.append({'check': label, 'passed': bool(condition)})
        if not condition:
            failures.append(label)

    require((root/'COMPLETED.json').exists(), 'Top-level run completion marker')
    for number, stage in enumerate(STAGES[:3], 1):
        for points in (1, 2):
            directory = root/stage/('points_'+str(points))
            label = stage+'/points_'+str(points)
            require((directory/'COMPLETED.json').exists(), label+' completion marker')
            require((directory/'index.html').exists(), label+' browsable report')
            train = pd.read_csv(directory/'training_data.csv', float_precision='round_trip')
            source = pd.read_csv(directory/'code11_benchmark/code11_training_data.csv', float_precision='round_trip')
            source = source[source.system.ne(HOLDOUT)].reset_index(drop=True)
            require(not train.system.eq(HOLDOUT).any(), label+' excludes held-out system from fitting')
            for column in ['system', 'component_index', 'x1', 'T_K', 'gamma', 'data_role']:
                require(np.array_equal(train[column].to_numpy(), source[column].to_numpy()), label+' unchanged training column '+column)
            counts = train.groupby(['system', 'component_index', 'data_role']).size().unstack(fill_value=0)
            require(len(counts) == 60, label+' 60 training liquidus branches')
            require(counts.selected_experimental.eq(points).all(), label+' exact sparse-point counts')
            require(counts.virtual_pure_endpoint.eq(100).all(), label+' 100 anchors per training branch')
            anchors = train[train.data_role.eq('virtual_pure_endpoint')]
            require(anchors.gamma.eq(1).all() and anchors.x_i.eq(1).all(), label+' unchanged pure-component gamma=1 boundary')
            require(anchors.groupby(['system', 'component_index']).T_K.nunique().eq(100).all(), label+' anchors span 100 distinct temperatures')
            systems = sorted(pd.read_csv(directory/'code11_benchmark/code11_fit_status.csv').system.unique())
            require(len(systems) == 31, label+' 31 mixtures retained')
            plots = directory/'plots'
            pngs = list(plots.glob('*.png'))
            require(len(pngs) == 93, label+' 62 contour and 31 SLE figures')
            require(len(list(plots.glob('*_contours.csv'))) == 62, label+' 62 contour data files')
            require(len(list(plots.glob('*_phase_curve.csv'))) == 31, label+' 31 phase curves')
            for system in systems:
                import re
                stem = re.sub(r'[^a-z0-9]+', '_', system.lower()).strip('_')
                for component in (0, 1):
                    frame = pd.read_csv(plots/(stem+'_component'+str(component)+'_contours.csv'))
                    require(len(frame) == 3721, label+' '+stem+' component '+str(component)+' full contour grid')
                    expected = not (number == 1 and system == HOLDOUT)
                    require(('full_ln_gamma_mean' in frame) == expected,
                            label+' '+stem+' component '+str(component)+' prediction availability')
                phase = pd.read_csv(plots/(stem+'_phase_curve.csv'))
                require(len(phase) == 101, label+' '+stem+' phase grid')
            for png in pngs:
                try:
                    with Image.open(png) as image:
                        image.verify()
                except Exception as error:
                    require(False, str(png.relative_to(root))+' invalid image: '+str(error))
            recorded = pd.read_csv(directory/'code11_benchmark/source_hashes.csv')
            for row in recorded.itertuples(index=False):
                digest = hashlib.sha256((directory/'code11_benchmark'/row.file).read_bytes()).hexdigest()
                original = hashlib.sha256((ROOT/row.source).read_bytes()).hexdigest()
                require(digest == row.sha256 == original, label+' preserved Code 11 hash '+row.file)
            predictions = pd.read_csv(directory/'experimental_liquidus_predictions.csv')
            require(len(predictions) == 294, label+' all 294 source phase observations evaluated')
            require(not predictions.duplicated(['system', 'Source Row']).any(), label+' no duplicated phase observations')
            if number > 1:
                models = list((directory/'models').glob('*.pt'))
                require(len(models) == 19, label+' all 19 primary-compound models saved')
            stage_counts.append({'stage': stage, 'points_per_branch': points,
                'n_mixtures': len(systems), 'n_contour_figures': 62, 'n_phase_figures': 31,
                'n_training_experimental_rows': int(train.data_role.eq('selected_experimental').sum()),
                'n_training_anchors': len(anchors), 'n_code11_files_hash_verified': len(recorded)})
    evaluation = root/STAGES[3]
    for points in (1, 2):
        directory = evaluation/('points_'+str(points))
        pngs = list(directory.glob('*.png'))
        require(len(pngs) == 32, 'Stage 4 points '+str(points)+' 31 comparison SLE figures and RMSE overview')
        for png in pngs:
            try:
                with Image.open(png) as image:
                    image.verify()
            except Exception as error:
                require(False, str(png.relative_to(root))+' invalid image: '+str(error))
        stage_counts.append({'stage': STAGES[3], 'points_per_branch': points,
            'n_mixtures': 31, 'n_contour_figures': 0, 'n_phase_figures': 31,
            'n_overview_figures': 1})
        require(len(pd.read_csv(directory/'all_experimental_predictions.csv')) == 882,
                'Stage 4 points '+str(points)+' all 3 models and 294 phase observations')
    for name in ['liquidus_summary.csv', 'contour_summary.csv', 'phase_coverage_and_warnings.csv',
                 'descriptor_collisions.csv', 'sharing_strength_and_bound_flags.csv',
                 'pure_boundary_diagnostics.csv', 'input_range_diagnostics.csv',
                 'liquidus_by_reference_reliability.csv']:
        require((evaluation/name).exists(), 'Stage 4 '+name)
    for page in root.rglob('index.html'):
        parser = Links()
        parser.feed(page.read_text(encoding='utf-8'))
        for href in parser.links:
            if href.startswith(('http:', 'https:', 'mailto:', '#')):
                continue
            target = unquote(href.split('#')[0])
            require((page.parent/target).exists(), 'HTML link '+str(page.relative_to(root))+' -> '+href)
    snapshot = root/'source_snapshot/data_processing/audit_partner_sharing_study.py'
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), snapshot)
    source_hash_path = root/'source_snapshot/source_hashes.csv'
    hashes = pd.read_csv(source_hash_path)
    relative = 'data_processing/audit_partner_sharing_study.py'
    hashes = hashes[hashes.file.ne(relative)]
    hashes = pd.concat([hashes, pd.DataFrame([{'file': relative,
        'sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest()}])], ignore_index=True)
    hashes.to_csv(source_hash_path, index=False)
    for row in hashes.itertuples(index=False):
        require(hashlib.sha256((root/'source_snapshot'/row.file).read_bytes()).hexdigest() == row.sha256,
                'Reproducibility source hash '+row.file)
    result = {'completed': not failures, 'n_checks': len(checks), 'n_failures': len(failures),
              'failures': failures, 'stage_counts': stage_counts, 'checks': checks,
              'scope': 'Artifact completeness, sparse selections, anchor coverage, data provenance, PNG integrity and local report links. Does not validate the scientific model or calibrate predictive uncertainty.'}
    (root/'completion_audit.json').write_text(json.dumps(result, indent=2))
    pd.DataFrame(stage_counts).to_csv(root/'completion_counts.csv', index=False)
    if not failures:
        for stage in STAGES:
            (root/stage/'COMPLETED.json').write_text(json.dumps({'points_per_branch': [1, 2],
                'artifact_audit_passed': True, 'audit': '../completion_audit.json'}, indent=2))
        for points in (1, 2):
            (evaluation/('points_'+str(points))/'COMPLETED.json').write_text(json.dumps({'stage': 4,
                'points_per_branch': points, 'artifact_audit_passed': True}, indent=2))
    page = root/'index.html'
    page_text = page.read_text(encoding='utf-8')
    if 'completion_audit.json' not in page_text:
        page.write_text(page_text+'<p><a href="completion_audit.json">Completion and provenance audit</a> | '
            '<a href="completion_counts.csv">Completed output counts</a></p>', encoding='utf-8')
    print(json.dumps({key: result[key] for key in ['completed', 'n_checks', 'n_failures', 'failures', 'stage_counts']}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    audit(parser.parse_args().output)
