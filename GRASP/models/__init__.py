from omegaconf import OmegaConf
import GRASP.models.bottleneck
def to_lower(env_name) -> str:
    return env_name.lower()

OmegaConf.register_new_resolver("to_lower", to_lower)