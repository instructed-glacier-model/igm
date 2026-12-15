import os

import yaml
from omegaconf import OmegaConf


def load_yaml_as_cfg(yaml_filename):
    from .utils import DictToObj

    script_dir = os.path.dirname(
        os.path.abspath(__file__)
    )  # Get the script's directory
    yaml_path = os.path.join(script_dir, yaml_filename)  # Build the full path

    with open(yaml_path, "r") as file:
        yaml_dict = yaml.safe_load(file)  # Load as dict

    return DictToObj(yaml_dict)  # Convert to object


def load_yaml_recursive(base_dir, exclude=None):
    """Load every YAML file under base_dir, nested by folder and file name.

    A file whose top-level keys name other files of its folder extends them, as in
    Hydra: iceflow_advanced.yaml holds `iceflow:` and is merged into iceflow.
    """
    excluded = set(exclude or [])
    config = {}
    for root, _, files in os.walk(base_dir):
        names = {os.path.splitext(file)[0] for file in files}
        for file in files:
            if file.endswith(".yaml") or file.endswith(".yml"):
                full_path = os.path.join(root, file)
                relative_path = os.path.relpath(full_path, base_dir)
                keys = (
                    relative_path.replace(".yaml", "").replace(".yml", "").split(os.sep)
                )
                if os.sep.join(keys) in excluded:
                    continue

                # Load the YAML file
                yaml_conf = OmegaConf.load(full_path)
                targets = [key for key in yaml_conf if key != "defaults"]

                # Nest it in the config dictionary
                sub_conf = config
                for key in keys[:-1]:
                    sub_conf = sub_conf.setdefault(key, {})
                if keys[-1] in yaml_conf:
                    sub_conf[keys[-1]] = OmegaConf.merge(
                        sub_conf.get(keys[-1], {}), yaml_conf[keys[-1]]
                    )
                elif targets and all(key in names for key in targets):
                    for key in targets:
                        sub_conf[key] = OmegaConf.merge(
                            sub_conf.get(key, {}), yaml_conf[key]
                        )
                else:
                    sub_conf[keys[-1]] = yaml_conf

    return OmegaConf.create(config)
