from utils import DotDict, _setup_repro
import os 
import torch
from recbole.config import Config
from recbole.trainer import Trainer
from recbole.utils import init_seed, init_logger
from logging import getLogger
from recbole.data import create_dataset, data_preparation
import traceback
import json
import pandas as pd

from models.adaptive_item_knn import AdaptiveItemKNN_BPR
from models.item_knn import ItemKNN

MODELS_MAPPING = {
    "BPR-ItemKNN": AdaptiveItemKNN_BPR,
    "ItemKNN": ItemKNN
}
MODEL_PARAMS = {
    "BPR-ItemKNN": ["embedding_size", "learning_rate"],
    "ItemKNN": ["k", "shrink"]
}

class Orchestrator:
    def __init__(self, config: DotDict, dataset):
        self.config = config
        self.custom_dataset = dataset

        # They must exists from dataset init
        self.tmp_folder =f"./{self.config.recbole_folder}"
        self.tmp_dataset_folder = "experiment_dataset"

        self.master_seed = int(getattr(config, "seed", 42))
        self.rng = _setup_repro(self.master_seed)

        self.original_model_name = self.config.recommender_model["model_name"]
        if not self.original_model_name:
            raise ValueError("Model name cannot be None")
        
        if self.original_model_name not in list(MODELS_MAPPING.keys()):
            raise ValueError(f"Model {self.original_model_name} not implemented yet")
        
        self.model_obj = MODELS_MAPPING[self.original_model_name] # Assign the custom class object
        
        # Set up results folder
        item_level = self.config["item_level"]
        eval_protocol = self.config["item_level"]
        experiment_folder_name = f"model={self.original_model_name}_itemLevel={item_level}_evalProt={eval_protocol}"

        self.results_folder = os.path.join("results", experiment_folder_name)
        os.makedirs(self.results_folder, exist_ok=True)

        config_path = os.path.join(self.results_folder, "config.json")
        with open(config_path, 'w') as f:
            json.dump(dict(self.config), f, indent=2)
        
        # Create first_train_eval subfolder
        first_train_eval_folder = os.path.join(self.results_folder, "first_train_eval")
        os.makedirs(first_train_eval_folder, exist_ok=True)
    
    def init_recbole_system(self):
        
        base_inter_cols = ["user_id", "item_id", "timestamp", "label"]

        self.parameter_dict = {
            'data_path': self.tmp_folder,
            'checkpoint_dir': os.path.join(self.tmp_folder, "checkpoints"),

            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "TIME_FIELD": "timestamp",
            "LABEL_FIELD": "label",

            "load_col": {
                "inter": base_inter_cols,
            },

            # Training settings
            "epochs": getattr(self.config.recommender_model, "epochs", 10),
            "eval_args": {
                "group_by": "user",
                "order": "TO",
                "split": {"LS": "valid_and_test"},
                "mode": "full"
            },
            "benchmark_filename": ["train", "val", "test"],
            
            # Reproducibility
            "reproducibility": True,
            "seed": self.master_seed,

            # Evaluation metrics
            "metrics": ["NDCG", "Recall", "Precision", "Hit", "ItemCoverage", "MRR", "MAP"],
            "topk": 20,
            "valid_metric": "NDCG@10",

            # Sample one neg for each pos
            "neg_sampling": {"uniform": 1},

            # GPU settings
            "use_gpu": torch.cuda.is_available(),
            "gpu_id": 0,
        }

        models_params = MODEL_PARAMS[self.original_model_name]
        for param in models_params:
            try:
                self.parameter_dict[param] = self.config.recommender_model[param]
            except Exception as e:
                traceback.print_exc()
                raise Exception(f"\n Probably a parameter of the models is missing -> {param} for model {self.original_model_name} \n")

        # Set model
        try:
            self.model_config = Config(
                model=self.model_obj,
                dataset="experiment_dataset",
                config_dict=self.parameter_dict
            )
            init_seed(self.model_config["seed"], self.model_config["reproducibility"])
            init_logger(self.model_config)
            self.logger = getLogger()
            self.logger.info(f"[Epoch 0] Full initialization complete")
        except Exception as e:
            raise Exception(f"Error during the configuration of the model -> {e}")
        
        # Set dataset
        try:
            self.recbole_dataset = create_dataset(self.model_config)
            self.train_data, self.valid_data, self.test_data = data_preparation(
                config=self.model_config,
                dataset=self.recbole_dataset
            )
            self.logger.info(self.train_data)
        except Exception as e:
            print(traceback.format_exc())
            raise Exception(f"Error during the initialization of the dataset -> {e}")
        
        # Really access the init of the custom model
        self.recbole_model = self.model_obj(self.model_config, self.recbole_dataset).to(self.model_config["device"])

    def train_eval(self):
        if not self.recbole_model or not self.train_data:
            raise RuntimeError("Model must be initialized first")
        
        trainer = Trainer(self.model_config, self.recbole_model)

        all_validation_results = []
        all_test_results = []
        all_train_losses = []

        # ---- store originals ----
        original_valid_epoch = trainer._valid_epoch
        original_train_epoch = trainer._train_epoch

        # ---- wrappers ----
        def custom_train_epoch(train_data, epoch_idx, loss_func=None, show_progress=False):
            train_loss = original_train_epoch(train_data, epoch_idx, loss_func, show_progress)
            all_train_losses.append(train_loss)
            return train_loss

        def custom_valid_epoch(valid_data, show_progress=False):
            valid_result = original_valid_epoch(valid_data, show_progress)
            all_validation_results.append(valid_result)
            # evaluate on test data every validation
            test_result = trainer.evaluate(self.test_data, load_best_model=False, show_progress=False)
            all_test_results.append(test_result)
            return valid_result
        
        # Apply custom train and eval func
        trainer._train_epoch = custom_train_epoch
        trainer._valid_epoch = custom_valid_epoch

        best_valid_result = trainer.fit(
            train_data=self.train_data,
            valid_data=self.valid_data,
            show_progress=True,
            saved=False
        )

        data_for_df = []
        max_epochs = max(len(all_train_losses), len(all_validation_results), len(all_test_results))
        for epoch in range(max_epochs):
            row = {"epoch": epoch}
            if epoch < len(all_train_losses):
                row["train_loss"] = all_train_losses[epoch]
            if epoch < len(all_validation_results):
                valid_data = all_validation_results[epoch]
                if isinstance(valid_data, dict):
                    for k, v in valid_data.items():
                        row[f"valid_{k}"] = v
                elif isinstance(valid_data, tuple):
                    if len(valid_data) >= 2 and isinstance(valid_data[1], dict):
                        for k, v in valid_data[1].items():
                            row[f"valid_{k}"] = v
                    elif len(valid_data) >= 1:
                        row["valid_score"] = valid_data[0]
            if epoch < len(all_test_results):
                for k, v in all_test_results[epoch].items():
                    row[f"test_{k}"] = v
            data_for_df.append(row)

        results_df = pd.DataFrame(data_for_df).set_index("epoch")
        val_cols = [c for c in results_df.columns if c.startswith("valid_")]
        test_cols = [c for c in results_df.columns if c.startswith("test_")]
        validation_df = results_df[val_cols].rename(columns=lambda c: c.replace("valid_", ""))
        test_df = results_df[test_cols].rename(columns=lambda c: c.replace("test_", ""))
        loss_df = results_df[["train_loss"]].copy() if "train_loss" in results_df.columns else pd.DataFrame()