import os
import io
import json
import shutil
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.datasets import (
    load_iris,
    load_wine,
    load_breast_cancer,
    load_diabetes,
    fetch_california_housing
)

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    LabelEncoder
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    AdaBoostClassifier,
    AdaBoostRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor
)

from sklearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor
)

from sklearn.svm import (
    SVC,
    SVR
)

from sklearn.naive_bayes import GaussianNB

from sklearn.neural_network import (
    MLPClassifier,
    MLPRegressor
)

warnings.filterwarnings("ignore")


# ============================================================
# CONFIG
# ============================================================

st.set_page_config(
    page_title="ML Model Hub",
    page_icon="🤖",
    layout="wide"
)

MODEL_DIR = "models"

os.makedirs(
    os.path.join(MODEL_DIR, "classification"),
    exist_ok=True
)

os.makedirs(
    os.path.join(MODEL_DIR, "regression"),
    exist_ok=True
)


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    .title {
        text-align:center;
        font-size:42px;
        font-weight:800;
    }

    .subtitle {
        text-align:center;
        color:gray;
        font-size:18px;
        margin-bottom:30px;
    }

    .best {
        padding:20px;
        border-radius:15px;
        border:2px solid #4CAF50;
        background:#E8F5E9;
        font-size:24px;
        font-weight:bold;
        text-align:center;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="title">🤖 ML MODEL HUB</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Automated Machine Learning Training, Evaluation, '
    'Prediction & Model Registry'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SESSION STATE
# ============================================================

defaults = {

    "data": None,

    "results": None,

    "trained_models": {},

    "best_model": None,

    "problem_type": None,

    "target_column": None,

    "selected_features": [],

    "label_encoder": None,

    "loaded_model": None,

    "loaded_metadata": None

}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ============================================================
# DATASET FUNCTIONS
# ============================================================

def load_builtin_dataset(name):

    if name == "Iris":

        data = load_iris()

    elif name == "Wine":

        data = load_wine()

    elif name == "Breast Cancer":

        data = load_breast_cancer()

    elif name == "Diabetes":

        data = load_diabetes()

    elif name == "California Housing":

        data = fetch_california_housing()

    else:

        return None

    df = pd.DataFrame(
        data.data,
        columns=data.feature_names
    )

    df["target"] = data.target

    return df


# ============================================================
# MODEL FUNCTIONS
# ============================================================

def classification_models(random_state):

    return {

        "Logistic Regression":
            LogisticRegression(
                max_iter=2000
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                random_state=random_state
            ),

        "Random Forest":
            RandomForestClassifier(
                random_state=random_state
            ),

        "Extra Trees":
            ExtraTreesClassifier(
                random_state=random_state
            ),

        "Gradient Boosting":
            GradientBoostingClassifier(
                random_state=random_state
            ),

        "AdaBoost":
            AdaBoostClassifier(
                random_state=random_state
            ),

        "Hist Gradient Boosting":
            HistGradientBoostingClassifier(
                random_state=random_state
            ),

        "KNN":
            KNeighborsClassifier(),

        "SVM":
            SVC(),

        "Naive Bayes":
            GaussianNB(),

        "MLP":
            MLPClassifier(
                max_iter=500,
                random_state=random_state
            )
    }


def regression_models(random_state):

    return {

        "Linear Regression":
            LinearRegression(),

        "Ridge":
            Ridge(),

        "Lasso":
            Lasso(),

        "Decision Tree":
            DecisionTreeRegressor(
                random_state=random_state
            ),

        "Random Forest":
            RandomForestRegressor(
                random_state=random_state
            ),

        "Extra Trees":
            ExtraTreesRegressor(
                random_state=random_state
            ),

        "Gradient Boosting":
            GradientBoostingRegressor(
                random_state=random_state
            ),

        "AdaBoost":
            AdaBoostRegressor(
                random_state=random_state
            ),

        "Hist Gradient Boosting":
            HistGradientBoostingRegressor(
                random_state=random_state
            ),

        "KNN":
            KNeighborsRegressor(),

        "SVR":
            SVR(),

        "MLP":
            MLPRegressor(
                max_iter=500,
                random_state=random_state
            )
    }


# ============================================================
# PARAMETER GRIDS
# ============================================================

def parameter_grid(
    model_name,
    problem_type
):

    if problem_type == "Classification":

        grids = {

            "Logistic Regression": {
                "model__C": [
                    0.1,
                    1,
                    10
                ]
            },

            "Decision Tree": {
                "model__max_depth": [
                    None,
                    5,
                    10,
                    20
                ]
            },

            "Random Forest": {
                "model__n_estimators": [
                    100,
                    200
                ],
                "model__max_depth": [
                    None,
                    10,
                    20
                ]
            },

            "Extra Trees": {
                "model__n_estimators": [
                    100,
                    200
                ],
                "model__max_depth": [
                    None,
                    10,
                    20
                ]
            },

            "Gradient Boosting": {
                "model__n_estimators": [
                    100,
                    200
                ],
                "model__learning_rate": [
                    0.05,
                    0.1
                ]
            },

            "KNN": {
                "model__n_neighbors": [
                    3,
                    5,
                    7
                ]
            },

            "SVM": {
                "model__C": [
                    0.1,
                    1,
                    10
                ],
                "model__kernel": [
                    "linear",
                    "rbf"
                ]
            },

            "MLP": {
                "model__hidden_layer_sizes": [
                    (50,),
                    (100,)
                ]
            }
        }

    else:

        grids = {

            "Ridge": {
                "model__alpha": [
                    0.01,
                    0.1,
                    1,
                    10
                ]
            },

            "Lasso": {
                "model__alpha": [
                    0.001,
                    0.01,
                    0.1
                ]
            },

            "Decision Tree": {
                "model__max_depth": [
                    None,
                    5,
                    10,
                    20
                ]
            },

            "Random Forest": {
                "model__n_estimators": [
                    100,
                    200
                ],
                "model__max_depth": [
                    None,
                    10,
                    20
                ]
            },

            "Extra Trees": {
                "model__n_estimators": [
                    100,
                    200
                ],
                "model__max_depth": [
                    None,
                    10,
                    20
                ]
            },

            "Gradient Boosting": {
                "model__n_estimators": [
                    100,
                    200
                ],
                "model__learning_rate": [
                    0.05,
                    0.1
                ]
            },

            "KNN": {
                "model__n_neighbors": [
                    3,
                    5,
                    7
                ]
            },

            "SVR": {
                "model__C": [
                    0.1,
                    1,
                    10
                ],
                "model__kernel": [
                    "linear",
                    "rbf"
                ]
            },

            "MLP": {
                "model__hidden_layer_sizes": [
                    (50,),
                    (100,)
                ]
            }
        }

    return grids.get(
        model_name,
        {}
    )


# ============================================================
# MODEL REGISTRY
# ============================================================

def model_directory(
    problem_type,
    model_name,
    version
):

    return os.path.join(
        MODEL_DIR,
        problem_type.lower(),
        model_name.replace(
            " ",
            "_"
        ),
        version
    )


def save_model(
    model,
    model_name,
    problem_type,
    version,
    metadata
):

    path = model_directory(
        problem_type,
        model_name,
        version
    )

    os.makedirs(
        path,
        exist_ok=True
    )

    model_path = os.path.join(
        path,
        "model.joblib"
    )

    metadata_path = os.path.join(
        path,
        "metadata.json"
    )

    joblib.dump(
        model,
        model_path
    )

    metadata["saved_at"] = (
        datetime.now().isoformat()
    )

    metadata["model_path"] = model_path

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            default=str
        )

    return model_path


def load_saved_model(
    problem_type,
    model_name,
    version
):

    path = model_directory(
        problem_type,
        model_name,
        version
    )

    model_path = os.path.join(
        path,
        "model.joblib"
    )

    metadata_path = os.path.join(
        path,
        "metadata.json"
    )

    if not os.path.exists(
        model_path
    ):

        raise FileNotFoundError(
            "Model not found."
        )

    model = joblib.load(
        model_path
    )

    metadata = {}

    if os.path.exists(
        metadata_path
    ):

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(
                file
            )

    return model, metadata


def list_saved_models():

    models = []

    if not os.path.exists(
        MODEL_DIR
    ):

        return models

    for problem in os.listdir(
        MODEL_DIR
    ):

        problem_path = os.path.join(
            MODEL_DIR,
            problem
        )

        if not os.path.isdir(
            problem_path
        ):

            continue

        for model_name in os.listdir(
            problem_path
        ):

            model_path = os.path.join(
                problem_path,
                model_name
            )

            if not os.path.isdir(
                model_path
            ):

                continue

            for version in os.listdir(
                model_path
            ):

                version_path = os.path.join(
                    model_path,
                    version
                )

                metadata_path = os.path.join(
                    version_path,
                    "metadata.json"
                )

                if os.path.exists(
                    metadata_path
                ):

                    try:

                        with open(
                            metadata_path,
                            "r",
                            encoding="utf-8"
                        ) as file:

                            metadata = json.load(
                                file
                            )

                        models.append(
                            metadata
                        )

                    except Exception:

                        pass

    return models


def delete_saved_model(
    problem_type,
    model_name,
    version
):

    path = model_directory(
        problem_type,
        model_name,
        version
    )

    if os.path.exists(path):

        shutil.rmtree(path)

        return True

    return False


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "⚙️ ML Model Hub"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 ML Pipeline",
        "📋 Model Registry"
    ]
)


# ============================================================
# ML PIPELINE
# ============================================================

if page == "🏠 ML Pipeline":

    st.header(
        "📊 1. Dataset"
    )

    dataset_option = st.selectbox(
        "Select Dataset",
        [
            "Upload CSV",
            "Iris",
            "Wine",
            "Breast Cancer",
            "Diabetes",
            "California Housing"
        ]
    )

    if dataset_option == "Upload CSV":

        uploaded_file = st.file_uploader(
            "📁 Upload CSV",
            type=["csv"]
        )

        if uploaded_file:

            try:

                df = pd.read_csv(
                    uploaded_file
                )

                st.session_state.data = df

            except Exception as e:

                st.error(str(e))

    else:

        if st.button(
            "Load Dataset",
            type="primary"
        ):

            try:

                st.session_state.data = (
                    load_builtin_dataset(
                        dataset_option
                    )
                )

            except Exception as e:

                st.error(str(e))


    df = st.session_state.data


    if df is None:

        st.info(
            "Upload or select a dataset."
        )

        st.stop()


    # ========================================================
    # DATA PREVIEW
    # ========================================================

    st.subheader(
        "Dataset Preview"
    )

    st.dataframe(
        df.head(20),
        use_container_width=True
    )


    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Rows",
        df.shape[0]
    )

    c2.metric(
        "Columns",
        df.shape[1]
    )

    c3.metric(
        "Missing",
        int(
            df.isnull().sum().sum()
        )
    )

    c4.metric(
        "Duplicates",
        int(
            df.duplicated().sum()
        )
    )


    # ========================================================
    # EDA
    # ========================================================

    st.header(
        "🔍 2. EDA & Cleaning"
    )

    tabs = st.tabs(
        [
            "Statistics",
            "Missing Values",
            "Duplicates",
            "Data Types",
            "Correlation"
        ]
    )


    with tabs[0]:

        st.dataframe(
            df.describe(
                include="all"
            ).T,
            use_container_width=True
        )


    with tabs[1]:

        missing_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Missing": df.isnull().sum(),
                "Percentage":
                    (
                        df.isnull().mean()
                        * 100
                    ).round(2)
            }
        )

        st.dataframe(
            missing_df,
            use_container_width=True
        )


    with tabs[2]:

        st.write(
            "Duplicates:",
            df.duplicated().sum()
        )


    with tabs[3]:

        dtype_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Type":
                    df.dtypes.astype(str)
            }
        )

        st.dataframe(
            dtype_df,
            use_container_width=True
        )


    with tabs[4]:

        numeric_df = df.select_dtypes(
            include=np.number
        )

        if numeric_df.shape[1] >= 2:

            st.dataframe(
                numeric_df.corr(),
                use_container_width=True
            )


    # ========================================================
    # CLEANING
    # ========================================================

    st.subheader(
        "🧹 Cleaning"
    )

    remove_duplicates = st.checkbox(
        "Remove duplicate rows",
        True
    )

    if st.button(
        "Apply Cleaning"
    ):

        clean_df = df.copy()

        if remove_duplicates:

            clean_df = (
                clean_df.drop_duplicates()
            )

        for column in clean_df.columns:

            if clean_df[
                column
            ].isnull().sum() > 0:

                if pd.api.types.is_numeric_dtype(
                    clean_df[column]
                ):

                    clean_df[
                        column
                    ] = clean_df[
                        column
                    ].fillna(
                        clean_df[
                            column
                        ].median()
                    )

                else:

                    clean_df[
                        column
                    ] = clean_df[
                        column
                    ].fillna(
                        clean_df[
                            column
                        ].mode()[0]
                    )

        st.session_state.data = clean_df

        st.success(
            "Cleaning completed."
        )

        st.rerun()


    # ========================================================
    # TARGET
    # ========================================================

    st.header(
        "🎯 3. Target & Features"
    )

    target_column = st.selectbox(
        "Target Column",
        df.columns
    )

    available_features = [
        col
        for col in df.columns
        if col != target_column
    ]

    selected_features = st.multiselect(
        "Features",
        available_features,
        default=available_features
    )

    if not selected_features:

        st.warning(
            "Select at least one feature."
        )

        st.stop()


    # ========================================================
    # PROBLEM DETECTION
    # ========================================================

    target = df[
        target_column
    ]

    unique_count = target.nunique()

    ratio = (
        unique_count / len(target)
    )


    if not pd.api.types.is_numeric_dtype(
        target
    ):

        detected = "Classification"

    elif unique_count <= 20 and ratio < 0.1:

        detected = "Classification"

    else:

        detected = "Regression"


    problem_type = st.radio(
        "Problem Type",
        [
            "Classification",
            "Regression"
        ],
        index=(
            0
            if detected == "Classification"
            else 1
        ),
        horizontal=True
    )

    st.info(
        f"Detected problem: {detected}"
    )


    # ========================================================
    # CONFIGURATION
    # ========================================================

    st.header(
        "⚙️ 4. Training Configuration"
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        test_size = st.slider(
            "Test Size",
            0.1,
            0.4,
            0.2,
            0.05
        )

    with c2:

        random_state = st.number_input(
            "Random State",
            0,
            9999,
            42
        )

    with c3:

        cv = st.slider(
            "CV Folds",
            2,
            10,
            3
        )


    scale = st.checkbox(
        "Standard Scaling",
        True
    )


    tuning_method = st.selectbox(
        "Hyperparameter Tuning",
        [
            "None",
            "GridSearchCV",
            "RandomizedSearchCV"
        ]
    )


    # ========================================================
    # PREPROCESSING
    # ========================================================

    X = df[
        selected_features
    ].copy()

    y = df[
        target_column
    ].copy()


    label_encoder = None


    if problem_type == "Classification":

        label_encoder = LabelEncoder()

        y = label_encoder.fit_transform(
            y.astype(str)
        )


    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()


    transformers = []


    if numeric_features:

        numeric_steps = [

            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            )
        ]

        if scale:

            numeric_steps.append(
                (
                    "scaler",
                    StandardScaler()
                )
            )

        transformers.append(
            (
                "numeric",
                Pipeline(
                    numeric_steps
                ),
                numeric_features
            )
        )


    if categorical_features:

        categorical_pipeline = Pipeline(
            [

                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent"
                    )
                ),

                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    )
                )

            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        )


    preprocessor = ColumnTransformer(
        transformers=transformers
    )


    # ========================================================
    # TRAIN
    # ========================================================

    st.header(
        "🚀 5. Train All Models"
    )

    if st.button(
        "🚀 TRAIN ALL MODELS",
        type="primary",
        use_container_width=True
    ):

        if problem_type == "Classification":

            models = classification_models(
                random_state
            )

        else:

            models = regression_models(
                random_state
            )


        try:

            X_train, X_test, y_train, y_test = (
                train_test_split(
                    X,
                    y,
                    test_size=test_size,
                    random_state=random_state,
                    stratify=(
                        y
                        if problem_type ==
                        "Classification"
                        else None
                    )
                )
            )

        except ValueError:

            X_train, X_test, y_train, y_test = (
                train_test_split(
                    X,
                    y,
                    test_size=test_size,
                    random_state=random_state
                )
            )


        results = []

        trained_models = {}

        progress = st.progress(0)

        status = st.empty()


        for i, (
            model_name,
            model
        ) in enumerate(
            models.items()
        ):

            status.write(
                f"Training {model_name}..."
            )


            pipeline = Pipeline(
                [
                    (
                        "preprocessor",
                        preprocessor
                    ),

                    (
                        "model",
                        model
                    )
                ]
            )


            try:

                grid = parameter_grid(
                    model_name,
                    problem_type
                )


                if tuning_method != "None" and grid:

                    if tuning_method == "GridSearchCV":

                        search = GridSearchCV(
                            pipeline,
                            grid,
                            cv=cv,
                            scoring=(
                                "f1_weighted"
                                if problem_type ==
                                "Classification"
                                else "r2"
                            ),
                            n_jobs=-1
                        )

                    else:

                        search = RandomizedSearchCV(
                            pipeline,
                            grid,
                            cv=cv,
                            n_iter=min(
                                5,
                                np.prod(
                                    [
                                        len(v)
                                        for v in grid.values()
                                    ]
                                )
                            ),
                            scoring=(
                                "f1_weighted"
                                if problem_type ==
                                "Classification"
                                else "r2"
                            ),
                            random_state=random_state,
                            n_jobs=-1
                        )


                    search.fit(
                        X_train,
                        y_train
                    )

                    trained_pipeline = (
                        search.best_estimator_
                    )

                    best_params = (
                        search.best_params_
                    )

                else:

                    pipeline.fit(
                        X_train,
                        y_train
                    )

                    trained_pipeline = pipeline

                    best_params = (
                        model.get_params()
                    )


                y_pred = (
                    trained_pipeline.predict(
                        X_test
                    )
                )


                if problem_type == "Classification":

                    accuracy = accuracy_score(
                        y_test,
                        y_pred
                    )

                    precision = precision_score(
                        y_test,
                        y_pred,
                        average="weighted",
                        zero_division=0
                    )

                    recall = recall_score(
                        y_test,
                        y_pred,
                        average="weighted",
                        zero_division=0
                    )

                    f1 = f1_score(
                        y_test,
                        y_pred,
                        average="weighted",
                        zero_division=0
                    )


                    results.append(
                        {
                            "Model": model_name,
                            "Accuracy": accuracy,
                            "Precision": precision,
                            "Recall": recall,
                            "F1": f1
                        }
                    )


                else:

                    mae = mean_absolute_error(
                        y_test,
                        y_pred
                    )

                    mse = mean_squared_error(
                        y_test,
                        y_pred
                    )

                    rmse = np.sqrt(
                        mse
                    )

                    r2 = r2_score(
                        y_test,
                        y_pred
                    )


                    results.append(
                        {
                            "Model": model_name,
                            "MAE": mae,
                            "MSE": mse,
                            "RMSE": rmse,
                            "R2": r2
                        }
                    )


                trained_models[
                    model_name
                ] = trained_pipeline


                # ==========================================
                # SAVE MODEL AUTOMATICALLY
                # ==========================================

                version = "v1"

                metadata = {

                    "model_name":
                        model_name,

                    "problem_type":
                        problem_type,

                    "version":
                        version,

                    "dataset_shape":
                        list(df.shape),

                    "target_column":
                        target_column,

                    "features":
                        selected_features,

                    "numeric_features":
                        numeric_features,

                    "categorical_features":
                        categorical_features,

                    "test_size":
                        test_size,

                    "random_state":
                        random_state,

                    "cv_folds":
                        cv,

                    "tuning_method":
                        tuning_method,

                    "best_parameters":
                        best_params,

                    "metrics":
                        results[-1],

                    "training_rows":
                        len(X_train),

                    "testing_rows":
                        len(X_test)

                }


                save_model(
                    trained_pipeline,
                    model_name,
                    problem_type,
                    version,
                    metadata
                )


            except Exception as e:

                st.warning(
                    f"{model_name} failed: {e}"
                )


            progress.progress(
                (i + 1) / len(models)
            )


        st.session_state.results = (
            pd.DataFrame(results)
        )

        st.session_state.trained_models = (
            trained_models
        )

        st.session_state.target_column = (
            target_column
        )

        st.session_state.selected_features = (
            selected_features
        )

        st.session_state.problem_type = (
            problem_type
        )

        st.session_state.label_encoder = (
            label_encoder
        )


        # BEST MODEL

        if not st.session_state.results.empty:

            if problem_type == "Classification":

                best_index = (
                    st.session_state.results[
                        "F1"
                    ].idxmax()
                )

            else:

                best_index = (
                    st.session_state.results[
                        "R2"
                    ].idxmax()
                )


            st.session_state.best_model = (
                st.session_state.results.loc[
                    best_index,
                    "Model"
                ]
            )


        status.success(
            "Training completed and models saved."
        )


    # ========================================================
    # RESULTS
    # ========================================================

    if st.session_state.results is not None:

        st.header(
            "📊 6. Evaluation"
        )

        results = (
            st.session_state.results
        )

        st.dataframe(
            results,
            use_container_width=True
        )


        # Chart

        if problem_type == "Classification":

            chart = results[
                [
                    "Model",
                    "Accuracy",
                    "F1"
                ]
            ].set_index(
                "Model"
            )

        else:

            chart = results[
                [
                    "Model",
                    "R2",
                    "RMSE"
                ]
            ].set_index(
                "Model"
            )


        st.bar_chart(
            chart
        )


        # ====================================================
        # BEST MODEL
        # ====================================================

        best_model_name = (
            st.session_state.best_model
        )


        st.header(
            "🏆 Best Model"
        )

        st.markdown(
            f"""
            <div class="best">
            🏆 {best_model_name}
            </div>
            """,
            unsafe_allow_html=True
        )


        best_model = (
            st.session_state.trained_models[
                best_model_name
            ]
        )


        # ====================================================
        # DOWNLOAD
        # ====================================================

        st.header(
            "💾 Download Best Model"
        )

        buffer = io.BytesIO()

        joblib.dump(
            best_model,
            buffer
        )

        buffer.seek(0)

        st.download_button(
            "⬇️ Download .joblib",
            buffer,
            "best_model.joblib",
            "application/octet-stream",
            use_container_width=True
        )


        # ====================================================
        # SINGLE PREDICTION
        # ====================================================

        st.header(
            "🔮 7. Single Prediction"
        )

        input_data = {}

        columns = st.columns(
            min(
                4,
                len(selected_features)
            )
        )


        for i, feature in enumerate(
            selected_features
        ):

            series = df[
                feature
            ]

            with columns[
                i % len(columns)
            ]:

                if pd.api.types.is_numeric_dtype(
                    series
                ):

                    input_data[
                        feature
                    ] = st.number_input(
                        feature,
                        value=float(
                            series.median()
                        )
                    )

                else:

                    options = (
                        series
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    input_data[
                        feature
                    ] = st.selectbox(
                        feature,
                        options
                    )


        if st.button(
            "🔮 Predict"
        ):

            input_df = pd.DataFrame(
                [input_data]
            )

            prediction = (
                best_model.predict(
                    input_df
                )
            )


            if problem_type == "Classification":

                if label_encoder:

                    prediction = (
                        label_encoder
                        .inverse_transform(
                            prediction.astype(int)
                        )
                    )

                st.success(
                    f"Prediction: {prediction[0]}"
                )

            else:

                st.success(
                    f"Prediction: {prediction[0]:.4f}"
                )


        # ====================================================
        # BATCH PREDICTION
        # ====================================================

        st.header(
            "📁 8. Batch Prediction"
        )

        batch_file = st.file_uploader(
            "Upload prediction CSV",
            type=["csv"],
            key="batch"
        )


        if batch_file:

            batch_df = pd.read_csv(
                batch_file
            )

            missing = [
                f
                for f in selected_features
                if f not in batch_df.columns
            ]


            if missing:

                st.error(
                    "Missing features: "
                    + ", ".join(missing)
                )

            else:

                if st.button(
                    "🚀 Predict Batch"
                ):

                    predictions = (
                        best_model.predict(
                            batch_df[
                                selected_features
                            ]
                        )
                    )


                    if problem_type == "Classification":

                        if label_encoder:

                            predictions = (
                                label_encoder
                                .inverse_transform(
                                    predictions.astype(int)
                                )
                            )


                    result = (
                        batch_df.copy()
                    )

                    result[
                        "prediction"
                    ] = predictions


                    st.dataframe(
                        result,
                        use_container_width=True
                    )


                    csv = (
                        result
                        .to_csv(
                            index=False
                        )
                        .encode()
                    )


                    st.download_button(
                        "⬇️ Download Predictions",
                        csv,
                        "predictions.csv",
                        "text/csv"
                    )


# ============================================================
# MODEL REGISTRY
# ============================================================

else:

    st.title(
        "📋 Model Registry"
    )


    saved_models = (
        list_saved_models()
    )


    if not saved_models:

        st.info(
            "No saved models found."
        )

        st.stop()


    registry_df = pd.DataFrame(
        saved_models
    )


    st.subheader(
        "📊 All Saved Models"
    )

    display_columns = [
        c
        for c in [
            "model_name",
            "problem_type",
            "version",
            "target_column",
            "dataset_shape",
            "saved_at"
        ]
        if c in registry_df.columns
    ]


    st.dataframe(
        registry_df[
            display_columns
        ],
        use_container_width=True
    )


    st.divider()


    # ========================================================
    # SELECT MODEL
    # ========================================================

    selected_index = st.selectbox(
        "Select Saved Model",
        range(
            len(saved_models)
        ),
        format_func=lambda i:
            (
                f"{saved_models[i]['model_name']} | "
                f"{saved_models[i]['problem_type']} | "
                f"{saved_models[i]['version']}"
            )
    )


    metadata = (
        saved_models[
            selected_index
        ]
    )


    model_name = metadata[
        "model_name"
    ]

    problem_type = metadata[
        "problem_type"
    ]

    version = metadata[
        "version"
    ]


    # ========================================================
    # MODEL DETAILS
    # ========================================================

    st.header(
        "🔎 Model Details"
    )


    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Model",
        model_name
    )

    c2.metric(
        "Problem",
        problem_type
    )

    c3.metric(
        "Version",
        version
    )


    st.subheader(
        "📂 Dataset"
    )

    st.write(
        "Dataset Shape:",
        metadata.get(
            "dataset_shape"
        )
    )

    st.write(
        "Target:",
        metadata.get(
            "target_column"
        )
    )

    st.write(
        "Features:",
        metadata.get(
            "features"
        )
    )


    st.subheader(
        "⚙️ Training"
    )

    training_info = {

        "Test Size":
            metadata.get(
                "test_size"
            ),

        "Random State":
            metadata.get(
                "random_state"
            ),

        "CV Folds":
            metadata.get(
                "cv_folds"
            ),

        "Tuning":
            metadata.get(
                "tuning_method"
            )

    }


    st.json(
        training_info
    )


    st.subheader(
        "📊 Metrics"
    )

    st.json(
        metadata.get(
            "metrics",
            {}
        )
    )


    st.subheader(
        "🔧 Best Parameters"
    )

    st.json(
        metadata.get(
            "best_parameters",
            {}
        )
    )


    # ========================================================
    # LOAD
    # ========================================================

    if st.button(
        "📥 LOAD MODEL",
        type="primary"
    ):

        try:

            model, loaded_metadata = (
                load_saved_model(
                    problem_type,
                    model_name,
                    version
                )
            )

            st.session_state.loaded_model = (
                model
            )

            st.session_state.loaded_metadata = (
                loaded_metadata
            )

            st.success(
                "Model loaded successfully."
            )

        except Exception as e:

            st.error(
                str(e)
            )


    # ========================================================
    # TEST LOADED MODEL
    # ========================================================

    if st.session_state.loaded_model is not None:

        st.header(
            "🧪 Test Loaded Model"
        )

        test_file = st.file_uploader(
            "Upload Test CSV",
            type=["csv"],
            key="saved_model_test"
        )


        if test_file:

            test_df = pd.read_csv(
                test_file
            )

            st.dataframe(
                test_df.head(),
                use_container_width=True
            )


            features = metadata[
                "features"
            ]


            missing = [
                feature
                for feature in features
                if feature not in test_df.columns
            ]


            if missing:

                st.error(
                    "Missing features: "
                    + ", ".join(missing)
                )

            else:

                if st.button(
                    "🧪 TEST MODEL"
                ):

                    model = (
                        st.session_state.loaded_model
                    )


                    X_test = test_df[
                        features
                    ]


                    predictions = (
                        model.predict(
                            X_test
                        )
                    )


                    result = (
                        test_df.copy()
                    )

                    result[
                        "prediction"
                    ] = predictions


                    st.success(
                        "Testing completed."
                    )


                    st.dataframe(
                        result,
                        use_container_width=True
                    )


                    csv = (
                        result
                        .to_csv(
                            index=False
                        )
                        .encode()
                    )


                    st.download_button(
                        "⬇️ Download Test Results",
                        csv,
                        "model_test_results.csv",
                        "text/csv"
                    )


    # ========================================================
    # DOWNLOAD SAVED MODEL
    # ========================================================

    st.header(
        "💾 Download Saved Model"
    )


    try:

        model_path = model_directory(
            problem_type,
            model_name,
            version
        )

        model_file = os.path.join(
            model_path,
            "model.joblib"
        )


        if os.path.exists(
            model_file
        ):

            with open(
                model_file,
                "rb"
            ) as file:

                model_bytes = file.read()


            st.download_button(
                "⬇️ Download Model",
                model_bytes,
                f"{model_name}_{version}.joblib",
                "application/octet-stream"
            )


    except Exception as e:

        st.error(
            str(e)
        )


    # ========================================================
    # DELETE MODEL
    # ========================================================

    st.header(
        "🗑️ Delete Model"
    )


    confirm_delete = st.checkbox(
        "I understand that this model will be permanently deleted."
    )


    if confirm_delete:

        if st.button(
            "🗑️ Delete Model"
        ):

            deleted = delete_saved_model(
                problem_type,
                model_name,
                version
            )


            if deleted:

                st.success(
                    "Model deleted."
                )

                st.rerun()

            else:

                st.error(
                    "Model could not be deleted."
                )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <center>

    🤖 <b>ML Model Hub</b>

    <br><br>

    Dataset → EDA → Cleaning → Features →
    Problem Detection → Training →
    Hyperparameter Tuning → Evaluation →
    Best Model → Save → Load → Test →
    Predict → Download

    </center>
    """,
    unsafe_allow_html=True
)