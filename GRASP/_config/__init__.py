from omegaconf import OmegaConf

def compute_ct_threshold(mean: float, std: float,value:float=-800.0) -> float:
    return (value - mean) / std


def to_lower(env_name) -> str:
    return env_name.lower()


OmegaConf.register_new_resolver("compute_ct_threshold", compute_ct_threshold,replace=True)
OmegaConf.register_new_resolver("to_lower", to_lower,replace=True)