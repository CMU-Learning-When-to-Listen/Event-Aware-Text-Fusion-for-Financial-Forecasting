"""Reproduce aggregate diagnostic curves; no private data or model loading."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Recorded aggregate training curves, keyed by diagnostic case.
CURVES = {'real64': [{'update': 0, 'train_mse': 0.9835187196731567, 'fraction_of_zero_predictor_mse': 1.0011679793338646, 'learning_rate': 0.001, 'seconds': 0.9761831536889076}, {'update': 50, 'train_mse': 0.5688397884368896, 'fraction_of_zero_predictor_mse': 0.5790476278309392, 'learning_rate': 0.001, 'seconds': 2.087548819370568}, {'update': 100, 'train_mse': 0.19562885165214539, 'fraction_of_zero_predictor_mse': 0.19913941462453316, 'learning_rate': 0.001, 'seconds': 2.414392522536218}, {'update': 150, 'train_mse': 0.0879346951842308, 'fraction_of_zero_predictor_mse': 0.08951268474095977, 'learning_rate': 0.001, 'seconds': 2.7390616005286574}, {'update': 200, 'train_mse': 0.05629268288612366, 'fraction_of_zero_predictor_mse': 0.05730285600980884, 'learning_rate': 0.001, 'seconds': 3.0600566435605288}, {'update': 250, 'train_mse': 0.03821112960577011, 'fraction_of_zero_predictor_mse': 0.038896828957344545, 'learning_rate': 0.001, 'seconds': 3.347074802033603}, {'update': 300, 'train_mse': 0.013776503503322601, 'fraction_of_zero_predictor_mse': 0.014023723086115693, 'learning_rate': 0.001, 'seconds': 3.6265605045482516}, {'update': 350, 'train_mse': 0.00958351232111454, 'fraction_of_zero_predictor_mse': 0.00975548860792396, 'learning_rate': 0.001, 'seconds': 3.9049748862162232}, {'update': 400, 'train_mse': 0.013674935325980186, 'fraction_of_zero_predictor_mse': 0.013920332266154155, 'learning_rate': 0.001, 'seconds': 4.183915663510561}, {'update': 450, 'train_mse': 0.003877181326970458, 'fraction_of_zero_predictor_mse': 0.003946757409888422, 'learning_rate': 0.001, 'seconds': 4.479952408000827}, {'update': 500, 'train_mse': 0.0034367945045232773, 'fraction_of_zero_predictor_mse': 0.003498467838642411, 'learning_rate': 0.001, 'seconds': 4.80210580304265}, {'update': 550, 'train_mse': 0.0025332120712846518, 'fraction_of_zero_predictor_mse': 0.0025786706037227536, 'learning_rate': 0.001, 'seconds': 5.135881457477808}, {'update': 600, 'train_mse': 0.002441881690174341, 'fraction_of_zero_predictor_mse': 0.002485701297415714, 'learning_rate': 0.001, 'seconds': 5.4591560661792755}, {'update': 650, 'train_mse': 0.001498207449913025, 'fraction_of_zero_predictor_mse': 0.0015250928073344977, 'learning_rate': 0.001, 'seconds': 5.754670864902437}, {'update': 700, 'train_mse': 0.0007847861852496862, 'fraction_of_zero_predictor_mse': 0.0007988691862994386, 'learning_rate': 0.001, 'seconds': 6.033596073277295}], 'synthetic_price': [{'update': 0, 'train_mse': 0.2152666449546814, 'fraction_of_zero_predictor_mse': 2.5362435564889294, 'learning_rate': 0.001, 'seconds': 0.002149454317986965}, {'update': 50, 'train_mse': 0.08510909974575043, 'fraction_of_zero_predictor_mse': 1.0027443214631606, 'learning_rate': 0.001, 'seconds': 0.3088467316702008}, {'update': 100, 'train_mse': 0.07614930719137192, 'fraction_of_zero_predictor_mse': 0.8971812132616835, 'learning_rate': 0.001, 'seconds': 0.64778221398592}, {'update': 150, 'train_mse': 0.015336684882640839, 'fraction_of_zero_predictor_mse': 0.1806948225522251, 'learning_rate': 0.001, 'seconds': 0.9798576859757304}, {'update': 200, 'train_mse': 0.002765239682048559, 'fraction_of_zero_predictor_mse': 0.03257969355735358, 'learning_rate': 0.001, 'seconds': 1.310927340760827}, {'update': 250, 'train_mse': 0.0006755156209692359, 'fraction_of_zero_predictor_mse': 0.007958837010497032, 'learning_rate': 0.001, 'seconds': 1.6426258003339171}], 'joint_interaction': [{'update': 0, 'train_mse': 1.0, 'fraction_of_zero_predictor_mse': 1.0, 'learning_rate': 0.001, 'seconds': 0.03226480260491371}, {'update': 50, 'train_mse': 0.9611810445785522, 'fraction_of_zero_predictor_mse': 0.9611810445785522, 'learning_rate': 0.001, 'seconds': 0.10042385943233967}, {'update': 100, 'train_mse': 0.3935609757900238, 'fraction_of_zero_predictor_mse': 0.3935609757900238, 'learning_rate': 0.001, 'seconds': 0.16363193839788437}, {'update': 150, 'train_mse': 0.006417485885322094, 'fraction_of_zero_predictor_mse': 0.006417485885322094, 'learning_rate': 0.001, 'seconds': 0.22743781842291355}, {'update': 200, 'train_mse': 2.414982645859709e-06, 'fraction_of_zero_predictor_mse': 2.414982645859709e-06, 'learning_rate': 0.001, 'seconds': 0.28854000102728605}]}

def main():
    base = Path(__file__).resolve().parent
    metrics = json.loads((base / "metrics.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), constrained_layout=True)
    for ax, case in zip(axes, metrics["cases"]):
        curve = CURVES[case["case"]]
        ax.plot([r["update"] for r in curve], [r["fraction_of_zero_predictor_mse"] for r in curve], label="Training MSE / zero MSE")
        ax.axhline(1, color="gray", linestyle=":", label="Zero baseline")
        ax.axhline(case["training_tolerance_fraction"], color="darkorange", linestyle="--", label="Declared fit tolerance")
        ax.set_yscale("log")
        ax.set_title(case["case"])
        ax.set_xlabel("Optimizer update")
        ax.grid(True, alpha=.2)
    axes[0].set_ylabel("Training MSE / zero predictor MSE (log)")
    axes[1].legend(fontsize=7)
    fig.suptitle("Debugging fit checks — not market validation scores", fontsize=13)
    fig.savefig(base / "training-curves.png", dpi=180)
    plt.close(fig)

if __name__ == "__main__":
    main()
