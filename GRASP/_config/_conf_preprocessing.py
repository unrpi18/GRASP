from dataclasses import dataclass, field
from typing import List,ClassVar
from hydra.core.config_store import ConfigStore


        
@dataclass
class JsonTemplate:
    # the order of the fields in the json file -> so we can use the zip function to assign values to the fields
    FIELD_ORDER: ClassVar[List[str]] = ['DATASET', 
                                        'SPLIT', 
                                        'NUM_TR', 
                                        'NUM_VAL', 
                                        'NUM_TS', 
                                        'TRAINING', 
                                        'VALIDATION', 
                                        'TESTING']
    DATASET: str = '${DATASET.NAME}'
    SPLIT: int = 0
    NUM_TR: int = 0
    NUM_VAL: int = 0
    NUM_TS: int = 0
    TRAINING: List[str] = field(default_factory=list)
    VALIDATION: List[str] = field(default_factory=list)
    TESTING: List[str] = field(default_factory=list)
    
    def __getattr__(self, field_name):
        if field_name in self.__dict__:
            return field_name
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{field_name}'")
    
          

@dataclass
class PreprocessingConfig:
    SPLIT_RATIOS: List[float] = (0.7, 0.3)
    SPLIT_NUMBER: int = 5
    JSON_TEMPLATE: JsonTemplate = JsonTemplate()


cs = ConfigStore.instance()
cs.store(name="preprocessing", node=PreprocessingConfig)
