"""Make upstream optimizer warnings visible in the comparison plot index."""
import html
import json
from pathlib import Path
import pandas as pd


def annotate_fit_status(output):
    output = Path(output)
    parameters = json.loads((output / 'code11_parameters.json').read_text())
    rows = []
    page = (output / 'index.html').read_text()
    for system, branches in parameters.items():
        failed = []
        for component, record in branches.items():
            messages = record['optimizer_warnings']
            failure = any('optimizer failed' in message.lower() for message in messages)
            rows.append({'system': system, 'component_index': int(component),
                         'optimizer_failure_warning': failure, 'warnings': ' | '.join(messages)})
            if failure:
                failed.append(str(int(component)+1))
        if failed:
            original = '<tr><td>' + html.escape(system) + '</td>'
            replacement = '<tr><td>' + html.escape(system) + '<br><strong>Code 11 optimizer warning: component(s) ' + ', '.join(failed) + '</strong></td>'
            page = page.replace(original, replacement)
    pd.DataFrame(rows).to_csv(output / 'code11_fit_status.csv', index=False)
    total = sum(r['optimizer_failure_warning'] for r in rows)
    marker = '<table><tr><th>Mixture</th>'
    banner = '<p><strong>Code 11 reported optimizer non-convergence for ' + str(total) + ' of ' + str(len(rows)) + ' component fits. These curves are diagnostic results. Affected mixtures are marked below.</strong> <a href="code11_fit_status.csv">Fit status</a></p>'
    if 'These curves are diagnostic results.' not in page:
        page = page.replace(marker, banner + marker)
    (output / 'index.html').write_text(page)
    return total
