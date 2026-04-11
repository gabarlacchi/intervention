import pandas as pd
import os
import json 
from datetime import datetime
import pickle 
import re
import matplotlib.pyplot as plt 
import numpy as np
from dateutil.relativedelta import relativedelta
import traceback
from pandas.api.types import is_datetime64_any_dtype as is_datetime

from utils import DotDict, get_consistent_users


class AmazonECommerceDataset:
    def __init__(self, config: DotDict, **kwargs):
        self.config = config

        self.dataset_root_path = f"./data/amazon_ecommerce"
        self.dataset_filename = "amazon-purchases.csv"
        self.dataset_features_filename = "survey.csv"

        self.item_level = self.config.item_level # must be a column within the dataframe

        self.eval_protocol = self.config.get("eval_protocol", "loo").lower()

        if not os.path.exists(os.path.join(self.dataset_root_path, self.dataset_filename)):
            raise Exception(f"\n Dataset not found -> {os.path.join(self.dataset_root_path, self.dataset_filename)} does not exists \n")

        try:
            if self.config.time_window is not None:
                if (re.match(r"^\d{4}-\d{4}$", self.config.time_window) is not None):
                    splitted = (self.config.time_window).split("-")
                    self.y1, self.y2 = int(splitted[0]), int(splitted[1])
                    self.n_years = (self.y2 - self.y1) + 1
                else:
                    raise Exception(f"\n Time window not recognized -> {self.config.time_window}. It must be something like '2011-2012' \n")
            else:
                    self.y1, self.y2 = None, None
        except Exception as e:
            print(traceback.format_exc())

        self.distribution_timeline_path = f"./cache_amazon_ecommerce/distribution_timeline_amazonecommerce.csv"
        self.unrolled_dataset_total_path = f"./cache_amazon_ecommerce/unrolled_total_{self.y1}-{self.y2}.csv"
        self.cache_mapping_strings_int_path_users = f"./cache_amazon_ecommerce/mapping_strings_int_{self.y1}-{self.y2}_users.csv"
        self.cache_mapping_strings_int_path_items = f"./cache_amazon_ecommerce/mapping_strings_int_{self.y1}-{self.y2}_items.csv"
        self.user_id = "user_id:token"
        self.item_id = "tracks_id:token"
        self.timestamp = "timestamp:float"

        # Recbole folder dataset - setup
        self.tmp_folder = f"./{self.config.recbole_folder}"
        self.tmp_dataset_folder = "experiment_dataset"
        if not os.path.exists(self.tmp_folder):
            os.makedirs(self.tmp_folder)
        if not os.path.exists(os.path.join(self.tmp_folder, self.tmp_dataset_folder)):
            os.makedirs(os.path.join(self.tmp_folder, self.tmp_dataset_folder))
    
    @staticmethod
    def _simple_tokenize(text, max_len=16):
        if pd.isna(text):
            return ""
        return " ".join(str(text).strip().lower().split()[:max_len])
    
    @staticmethod
    def _to_bool01(series, true_vals=["yes", "Yes", "y", "Y", "1"], false_vals=["no", "No", "n", "N", "0"]):
        s = series.astype(str).str.strip().str.lower()
        arr = np.where(
            s.isin(true_vals), 1.0,
            np.where(s.isin(false_vals), 0.0, np.nan)
        )
        return pd.Series(arr, index=series.index, dtype="float")
    
    @staticmethod
    def _rome_midnight_and_epoch(dt_series):
        dt = pd.to_datetime(dt_series, utc=True, errors="coerce").dt.tz_convert("Europe/Rome").dt.normalize()
        ts = (dt.astype("int64") // 10**9).astype(float)

        return dt, ts
    
    @staticmethod
    def _unroll_by_interaction_count(df: pd.DataFrame):
        if "interaction_count:float" not in df.columns:
            return df.copy()

        cnt = (
            pd.to_numeric(df["interaction_count:float"], errors="coerce")
            .fillna(1)
            .astype(int)
            .clip(lower=1)
        )
        idx = np.repeat(np.arange(len(df)), cnt.to_numpy())
        unrolled = df.iloc[idx].copy()
        unrolled["interaction_count:float"] = 1.0

        return unrolled
    
    @staticmethod
    def _save_cache(df: pd.DataFrame, path: str) -> None:
        df_to_save = df.copy()
        for col in ["date", "__rome_date"]:
            if col in df_to_save.columns:
                df_to_save[col] = pd.to_datetime(df_to_save[col], errors="coerce").dt.strftime("%Y-%m-%dT%H:%M:%S")

        df_to_save.to_csv(path, index=True)
    
    @staticmethod
    def _load_cache(path: str) -> pd.DataFrame:
        df = pd.read_csv(path, index_col=0, parse_dates=["date", "__rome_date"], infer_datetime_format=True)
        for col in ["date", "__rome_date"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

        return df
    
    @staticmethod
    def _ensure_timestamp_from_rome_date(df: pd.DataFrame) -> pd.DataFrame:
            if "__rome_date" not in df.columns:
                return df  # nothing to do

            dt = pd.to_datetime(df["__rome_date"], errors="coerce")

            # If tz-aware, convert to UTC then drop tz to get epoch ns
            if getattr(dt.dt, "tz", None) is not None:
                dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)

            # Convert to seconds since epoch (float); avoid int(Timestamp) path
            df["timestamp"] = dt.view("int64") / 1e9
            return df
    def setup(self) -> None:
        if not self.config.use_cache or not os.path.exists(self.unrolled_dataset_total_path):
            df_dataset = pd.read_csv(
                os.path.join(self.dataset_root_path, self.dataset_filename),
                sep=",",
                low_memory=False,
            )
            df_features = pd.read_csv(
                os.path.join(self.dataset_root_path, self.dataset_features_filename),
                sep=",",
                low_memory=False,
            )

            # User and item features
            df_features = df_features[
                [
                    "Survey ResponseID",
                    "Q-demos-state",
                    "Q-demos-age",
                    "Q-demos-race",
                    "Q-demos-education",
                    "Q-demos-income",
                    "Q-demos-gender",
                    "Q-amazon-use-how-oft",
                    "Q-substance-use-cigarettes",
                    "Q-personal-diabetes",
                ]
            ].rename(
                columns={
                    "Q-demos-state": "us_origin_state",
                    "Q-demos-age": "age",
                    "Q-demos-race": "race",
                    "Q-demos-education": "education",
                    "Q-demos-income": "income",
                    "Q-demos-gender": "gender",
                    "Q-amazon-use-how-oft": "how_often_use_amazon",
                    "Q-substance-use-cigarettes": "smoke_cigarettes",
                    "Q-personal-diabetes": "has_diabet",
                    "Survey ResponseID": "user_id",
                }
            )

            # Drop rows with required fields missing
            nan_columns = [
                "Order Date",
                "Quantity",
                "Shipping Address State",
                "ASIN/ISBN (Product Code)",
                "Category",
                "Survey ResponseID",
            ]
            df_dataset = df_dataset.dropna(subset=nan_columns)

            # Assure date format
            if not is_datetime(df_dataset["Order Date"]):
                parsed = pd.to_datetime(df_dataset["Order Date"], errors="coerce")
                bad = df_dataset.loc[parsed.isna() & df_dataset["Order Date"].notna(), "Order Date"]
                if not bad.empty:
                    raise ValueError(
                        f"{len(bad)} values in 'Order Date' failed to parse, e.g.: {bad.head().tolist()}"
                    )
                df_dataset["Order Date"] = parsed

            df_dataset = df_dataset.sort_values("Order Date", na_position="last").rename(
                columns={
                    "Order Date": "date",
                    "Purchase Price Per Unit": "price_per_unit",
                    "Quantity": "quantity",
                    "Shipping Address State": "state",
                    "Survey ResponseID": "user_id",
                    "Category": "category",
                    "ASIN/ISBN (Product Code)": "item_id",
                }
            )

            unroll_df = []
            for _, row in df_dataset.iterrows():
                q = int(row["quantity"])
                for _ in range(q):
                    new_row = row.copy()
                    new_row["quantity"] = 1
                    unroll_df.append(new_row)

            df_unrolled_dataset_total = pd.DataFrame(unroll_df, columns=df_dataset.columns)

            if self.y1 and self.y2:
                df_unrolled_dataset_total = df_unrolled_dataset_total[
                    (df_unrolled_dataset_total["date"].dt.year >= self.y1)
                    & (df_unrolled_dataset_total["date"].dt.year <= self.y2)
                ]

            self.unrolled_dataset_total = pd.merge(
                df_unrolled_dataset_total, df_features, how="left", on="user_id"
            )

            self.unrolled_dataset_total = self.pre_process_dataset_features(self.unrolled_dataset_total)

            # Drop if they exist
            drop_cols = [c for c in ["state", "us_origin_state", "Title"] if c in self.unrolled_dataset_total.columns]
            if drop_cols:
                self.unrolled_dataset_total.drop(columns=drop_cols, inplace=True)

            # Ensure timestamp exists before saving (optional but useful)
            self.unrolled_dataset_total = self._ensure_timestamp_from_rome_date(self.unrolled_dataset_total)

            # Save cache with deterministic datetime serialization
            self._save_cache(self.unrolled_dataset_total, self.unrolled_dataset_total_path)

        else:
            self.unrolled_dataset_total = self._load_cache(self.unrolled_dataset_total_path)
            self.unrolled_dataset_total = self._ensure_timestamp_from_rome_date(self.unrolled_dataset_total)

    def pre_process_dataset_features(self, df):
        df["age"] = df.get("age").map(self._simple_tokenize).fillna("")
        df["race"] = df.get("race").map(self._simple_tokenize).fillna("")
        df["education"] = df.get("education").map(self._simple_tokenize).fillna("")
        df["income"] = df.get("income").map(self._simple_tokenize).fillna("")
        df["gender"] = df.get("gender").astype(str).str.strip().str.title()
        df.loc[~df["gender"].isin(["Male", "Female", "Other"]), "gender"] = "Other"
        df["how_often_use_amazon"] = df.get("how_often_use_amazon").map(self._simple_tokenize).fillna("")
        df["smoke_cigarettes"] = self._to_bool01(df.get("smoke_cigarettes")).fillna(0)
        df["has_diabet"] = self._to_bool01(df.get("has_diabet")).fillna(0)

        if self.item_level == "item_id":
            df["category"] = df.get("category").map(self._simple_tokenize).fillna("")
            df["title"] = df.get("Title").map(self._simple_tokenize).fillna("")

        base_time_col = "timestamp" if "timestamp" in df.columns else "date"
        df["__rome_date"], _ = self._rome_midnight_and_epoch(df[base_time_col])

        categorical_cols = ["user_id", "item_id", "age", "race", "education", 
                            "income", "gender", "how_often_use_amazon"]
        if self.item_level == "item_id":
            categorical_cols.extend(["category"])  # Don't convert 'title' as it's a sequence

        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].astype('category')

        age_map = {
            '18 - 24 years': 21,
            '25 - 34 years': 30,
            '35 - 44 years': 40,
            '45 - 54 years': 50,
            '55 - 64 years': 60,
            '65 and older': 70
        }
        df['age'] = df['age'].map(age_map).astype('float32')

        # Income
        income_map = {
            'less than $25,000': 12.5,
            '$25,000 - $49,999': 37.5,
            '$50,000 - $74,999': 62.5,
            '$75,000 - $99,999': 87.5,
            '$100,000 - $149,999': 125.0,
            '$150,000 or more': 175.0
        }
        df['income'] = df['income'].map(income_map).astype('float32')

        # Education
        education_map = {
            'some high school or less': 'some_high_school',
            'high school diploma or ged': 'high_school',
            "bachelor's degree": 'bachelor',
            'graduate or professional degree (ma, ms, mba, etc.)': 'graduate',
            'prefer not to say': 'unknown'
        }
        df['education'] = (
            df['education']
            .map(education_map)
            .fillna('unknown')
            .astype('string')
        )

        # Gender
        gender_map = {
            'Male': 'M',
            'Female': 'F',
            'Other': 'O',
            'prefer not to say': 'unknown'
        }

        df['gender'] = (
            df['gender']
            .astype('string')
            .map(gender_map)
            .fillna('unknown')
        )

        race_categories = [
            'white or caucasian',
            'black or african american',
            'asian',
            'american indian/native american or alaska native',
            'native hawaiian or other pacific islander',
            'other'
        ]

        # normalize race text
        df['race'] = (
            df['race']
            .astype('string')
            .str.lower()
            .fillna('')
        )
        #Group the race
        race_categories = [
            'white or caucasian',
            'black or african american',
            'asian',
            'american indian/native american or alaska native',
            'native hawaiian or other pacific islander',
            'other'
        ]

        for race in race_categories:
            col_name = 'race_' + re.sub(r'[^a-z]+', '_', race).strip('_')
            df[col_name] = df['race'].str.contains(race, regex=False).astype('float32')

        df = df.drop(columns=['race'])

        # Amazon frequency
        freq_map = {
            'less than 5 times per month': 2.5,
            '5 - 10 times per month': 7.5,
            'more than 10 times per month': 15.0
        }

        df['amazon_freq'] = (
            df['how_often_use_amazon']
            .map(freq_map)
            .astype('float32')
        )
        df = df.drop(columns=['how_often_use_amazon'])
        
        df['user_id'] = df['user_id'].astype('string')

        return df

    def _to_recbole(self, df: pd.DataFrame) -> None:
        # Sometime gave me errors, ensure rome midnight
        if "__rome_date" not in df.columns:
            base_time_col = "timestamp" if "timestamp" in df.columns else "date"
            df["__rome_date"], _ = self._rome_midnight_and_epoch(df[base_time_col])

        # Check also timestamp
        if "timestamp" not in df.columns:
            df["timestamp"] = (pd.to_datetime(df["__rome_date"], utc=False).astype("int64") // 10**9).astype(float)
        else:
            df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").astype(float)

        # USER FEATURES
        user_feats = df.sort_values("__rome_date")

        user_df = user_feats.rename(columns={
            "user_id": "user_id:token",
            "age": "age:float",
            "income": "income:float",
            "amazon_freq": "amazon_freq:float",
            "education": "education:token",
            "gender": "gender:token",
            "race_white_or_caucasian": "race_white_or_caucasian:float",
            "race_black_or_african_american": "race_black_or_african_american:float",
            "race_asian": "race_asian:float",
            "race_american_indian_native_american_or_alaska_native": "race_american_indian_native_american_or_alaska_native:float",
            "race_native_hawaiian_or_other_pacific_islander": "race_native_hawaiian_or_other_pacific_islander:float",
            "race_other": "race_other:float",
            "smoke_cigarettes": "smoke_cigarettes:float",
            "has_diabet": "has_diabet:float",
        })

        user_df.to_csv(
            os.path.join(self.tmp_folder, self.tmp_dataset_folder, "experiment_dataset.user"),
            index=False,
            sep="\t"
        )

        # ITEM FEATURES
        if self.item_level == "item_id":
            item_feats = (
                df.sort_values("__rome_date")
                .loc[:, ["item_id", "category"]]
            )

            item_df = item_feats.rename(columns={
                "item_id": "item_id:token",
                "category": "category:token",
            })

        elif self.item_level == "category":
            item_feats = (
                df.sort_values("__rome_date")
                .drop_duplicates("item_id", keep="last")
                .loc[:, ["item_id"]]
            )
            if hasattr(self, "items_ids") and self.items_ids is not None:
                item_feats = item_feats[item_feats["item_id"].isin(self.items_ids)]

            item_df = item_feats.rename(columns={"item_id": "item_id:token"})
        else:
            raise ValueError(f"Unsupported item_level={self.item_level}. Expected 'item_id' or 'category'.")

        item_df.to_csv(
            os.path.join(self.tmp_folder, self.tmp_dataset_folder, "experiment_dataset.item"),
            index=False,
            sep="\t"
        )

        # Build interactions (aggregate implicit feedback into interaction_count)

        if self.item_level == "category":
            if "category" not in df.columns:
                raise ValueError("item_level='category' requires a 'category' column in df.")
            df["__item_token"] = df["category"].astype("string")
        else:
            if "item_id" not in df.columns:
                raise ValueError("item_level='item_id' requires an 'item_id' column in df.")
            df["__item_token"] = df["item_id"].astype("string")

        # ---- FIXED GROUPBY (single agg; no rename/reset_index issues) ----
        inter_src = df.loc[:, ["user_id", "__item_token", "timestamp", "date"]].copy()

        grouped = (
            inter_src
            .groupby(["user_id", "__item_token", "timestamp"], observed=True, as_index=False)
            .agg(
                interaction_count=("date", "size"),
                date=("date", "first"),
            )
        )
        grouped["label"] = 1.0
        # ---------------------------------------------------------------

        grouped = grouped.rename(columns={
            "user_id": "user_id:token",
            "__item_token": "item_id:token",
            "timestamp": "timestamp:float",
            "interaction_count": "interaction_count:float",
            "label": "label:float",
        })

        cols = ["user_id:token", "item_id:token", "timestamp:float", "label:float", "interaction_count:float", "date"]
        grouped = grouped.loc[:, cols].sort_values(["user_id:token", "timestamp:float", "item_id:token"])

        if self.eval_protocol == "loo":
            train_parts, val_parts, test_parts = [], [], []

            for u, u_df in grouped.groupby("user_id:token", sort=False):
                if len(u_df) < 3:
                    continue
                train_parts.append(u_df.iloc[:-2])
                val_parts.append(u_df.iloc[-2:-1])
                test_parts.append(u_df.iloc[-1:])

            if not train_parts:
                raise ValueError("LOO split produced empty training set. Check filtering and minimum user history.")

            self.working_train_df = pd.concat(train_parts, ignore_index=True)
            self.working_val_df = pd.concat(val_parts, ignore_index=True)
            self.working_test_df = pd.concat(test_parts, ignore_index=True)

            # Remove date column, not needed anymore
            self.working_train_df = self.working_train_df.drop(columns=["date"])
            self.working_val_df = self.working_val_df.drop(columns=["date"])
            self.working_test_df = self.working_test_df.drop(columns=["date"])

            self.working_train_df.to_csv(
                os.path.join(self.tmp_folder, self.tmp_dataset_folder, "experiment_dataset.train.inter"),
                index=False,
                sep="\t",
            )
            self.working_val_df.to_csv(
                os.path.join(self.tmp_folder, self.tmp_dataset_folder, "experiment_dataset.val.inter"),
                index=False,
                sep="\t",
            )
            self.working_test_df.to_csv(
                os.path.join(self.tmp_folder, self.tmp_dataset_folder, "experiment_dataset.test.inter"),
                index=False,
                sep="\t",
            )

            # PRINT STATISTICS OF THE SAVED DATASET
            self.init_expanded_full = pd.concat([self.working_train_df, self.working_val_df, self.working_test_df])

            n_users = self.init_expanded_full["user_id:token"].nunique()
            n_items = self.init_expanded_full["item_id:token"].nunique()
            n_interactions = self.init_expanded_full.shape[0]

            first_date = pd.to_datetime(self.init_expanded_full["timestamp:float"], unit="s").min()
            last_date = pd.to_datetime(self.init_expanded_full["timestamp:float"], unit="s").max()

            print(f"\n --- RECBOLE LOADED DATASET METADATA --- \n")
            print(f"\n Number of users: {n_users}")
            print(f"\n Number of items: {n_items}")
            print(f"\n Number of interactions: {n_interactions}")
            print(f"\n First date: {first_date}")
            print(f"\n Last date: {last_date}")
        



