from .cw_regenerate import CW_Regenerate
from .cw_self_refine import CW_SelfRefine
from .cw_mad import CW_MAD
from .cw_som import CW_SoM
from .cw_cot import CW_COT
from .cw_mad_heto_persona import CW_MAD_Heto_Persona
from .cw_mad_cognitive import CW_MAD_Cognitive

method2class = {
    "cw_regenerate": CW_Regenerate,
    "cw_self_refine": CW_SelfRefine,
    "cw_mad": CW_MAD,
    "cw_som": CW_SoM,
    "cw_cot": CW_COT,
    "cw_mad_heto_persona": CW_MAD_Heto_Persona,
    "cw_mad_cognitive": CW_MAD_Cognitive,
}

def get_method_class(method_name, dataset_name=None):
    
    # lowercase the method name
    method_name = method_name.lower()
    
    all_method_names = method2class.keys()
    matched_method_names = [sample_method_name for sample_method_name in all_method_names if method_name in sample_method_name]
    
    if len(matched_method_names) > 0:
        if dataset_name is not None:
            # lowercase the dataset name
            dataset_name = dataset_name.lower()
            # check if there are method names that contain the dataset name
            matched_method_data_names = [sample_method_name for sample_method_name in matched_method_names if sample_method_name.split('_')[-1] in dataset_name]
            if len(matched_method_data_names) > 0:
                method_name = matched_method_data_names[0]
                if len(matched_method_data_names) > 1:
                    print(f"[WARNING] Found multiple methods matching {dataset_name}: {matched_method_data_names}. Using {method_name} instead.")
    else:
        raise ValueError(f"[ERROR] No method found matching {method_name}. Please check the method name.")
    
    return method2class[method_name]
