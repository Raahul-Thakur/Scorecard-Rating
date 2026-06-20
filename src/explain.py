import shap

def shap_explainer(model, X_sample):
    """
    For XGBoost/LightGBM: TreeExplainer.
    For linear models: LinearExplainer (sometimes needs background).
    """
    name = model.__class__.__name__.lower()
    if "xgb" in name or "lgb" in name or "cat" in name:
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, X_sample, feature_perturbation="interventional")
    return explainer
