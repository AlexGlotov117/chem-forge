# To setup conda use: eval "$(/home/aglotov/miniconda3/bin/conda shell.bash hook)"
# Use CEARun

import os
from models.propertyPredictor import MTGPR_Tm_Hfus_Hf
from data_processing.dataProcessing import prepare_MTGPR_Tm_Hfus_Hf
import shap
from encoders.chemicals import MolecularEncoder
from data_processing.dataProcessing import extract_smiles_and_targets
import matplotlib.pyplot as plt


if __name__ == "__main__":
    # USER PROVIDED INPUTS
    model_name = "TestRSME002335"
    # model_name = "RSME_v5"

    # ====================================================================================
    # Train/load model
    print(f"=== Model Training ===")
    predictor = MTGPR_Tm_Hfus_Hf(model_name=model_name)

    saved_model_name = predictor.model_name
    print(f"Using model name: {saved_model_name}")

    # prop_predictor.train_and_save(train_filepath="data/input/MTGPR_Tm_Hfus_Hf/train_TBABH.xlsx", test_filepath="data/input/MTGPR_Tm_Hfus_Hf/test_TBABH.xlsx")
    predictor.load_model()

    encoder = MolecularEncoder(output_dir="data/output")

    train_filepath="data/input/MTGPR_Tm_Hfus_Hf/train_TBABH.xlsx"
    test_filepath="data/input/MTGPR_Tm_Hfus_Hf/test_TBABH_v2.xlsx"
    task="dH_f"
    smiles_train, Y_train_raw = extract_smiles_and_targets(train_filepath)
    smiles_test, Y_test_raw = extract_smiles_and_targets(test_filepath)

    X_bg_df = predictor.encoder.transform_features(smiles_train)
    X_test_df = predictor.encoder.transform_features(smiles_test)

    # Summarize background data for faster SHAP calculation
    X_bg_summary = shap.kmeans(X_bg_df, 10)

    # 3. Define target-specific prediction function (e.g., T_m)
    predict_tm = lambda x: predictor.predict_from_features(x, task=task)

    # 4. Initialize Explainer & Calculate SHAP values
    explainer = shap.KernelExplainer(predict_tm, X_bg_summary)
    shap_values = explainer(X_test_df)

    # 5. Visualizations
    # Summary Beeswarm Plot across test molecules
    # shap.plots.beeswarm(shap_values, show=False)
    # plt.savefig("shap_beeswarm.png", bbox_inches="tight", dpi=300)

    # Individual Molecule Waterfall Plot
    output_dir = os.path.join(predictor.output_dir, "shap_waterfall_plots")
    os.makedirs(output_dir, exist_ok=True)

    # 2. Loop through every sample in shap_values
    for i, single_shap in enumerate(shap_values):
        # Generate plot without displaying
        shap.plots.waterfall(single_shap, show=False)
        
        # Optional: add SMILES string or identifier to plot title
        smiles_label = smiles_test[i] if 'smiles_test' in locals() else f"Sample {i}"
        plt.title(f"Target: {task} | {smiles_label}", fontsize=10, pad=12)
        
        # Save image with a unique filename
        save_path = os.path.join(output_dir, f"shap_waterfall_{task}_sample_{i}.png")
        plt.savefig(save_path, bbox_inches="tight", dpi=300)
        
        # Clear and close figure to prevent memory leakage and plot overlap
        plt.close()

    print(f"Saved {len(shap_values)} waterfall plots to '{output_dir}'.")


    # print(f"=== Workflow Preparation ===")
    # filled_path, combos_path = prepare_MTGPR_Tm_Hfus_Hf(
    #     excel_path="data/input/pureComponents_2026DecJANNAF_testing_predicted.xlsx",
    #     # excel_path="data/input/pureComponents.xlsx",
    #     predictor=prop_predictor,
    #     combination_arities=[2],
    #     output_dir="data/output/20260922"
    # )