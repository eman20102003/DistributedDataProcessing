import streamlit as st
import pandas as pd
import time

from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.clustering import KMeans
from pyspark.ml.regression import LinearRegression
from pyspark.ml.classification import LogisticRegression, DecisionTreeClassifier, RandomForestClassifier
from pyspark.sql.functions import when, col
from pyspark.sql.types import FloatType
from pyspark.sql.functions import udf
from datetime import datetime


# ================================
# Google Drive (للتخزين)
# ================================

import os
import getpass

user = getpass.getuser()  # اسم المستخدم في Colab
RESULTS_DIR = f"/content/drive/MyDrive/DistributedResults/{user}"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ----------------------------
# Spark Session
# ----------------------------
spark = SparkSession.builder \
    .appName("DistributedDataProcessingService") \
    .getOrCreate()

# ----------------------------
# UI - Sidebar
# ----------------------------
st.sidebar.title("إعدادات التحليل")

analysis_type = st.sidebar.selectbox(
    "نوع التحليل",
    [
        "إحصاءات وصفية",
        "KMeans Clustering",
        "Linear Regression",
        "Logistic Regression",
        "Decision Tree Classification",
        "Random Forest Classification"
    ]
)

cores_choice = st.sidebar.selectbox(
    "عدد الـ executors/cores",
    [1, 2, 4, 8]
)

k_clusters = st.sidebar.slider(
    "عدد المجموعات (KMeans)",
    min_value=2,
    max_value=10,
    value=3
)

run_btn = st.sidebar.button("تشغيل التحليل")

# ----------------------------
# Main UI
# ----------------------------
st.title("خدمة معالجة البيانات الموزعة")
st.write("ارفع ملف بيانات لتنفيذ تحليلات موزعة باستخدام Apache Spark")

uploaded_file = st.file_uploader(
    "اختر ملف CSV, JSON, TXT أو PDF",
    type=["csv", "json", "txt", "pdf"]
)

# --------------------------------
# Processing
# --------------------------------
if uploaded_file is not None:

        # ============================
        # قراءة البيانات (مضاف فقط)
        # ============================
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)

        elif uploaded_file.name.endswith(".json"):
            df = pd.read_json(uploaded_file)

        elif uploaded_file.name.endswith(".txt"):
            df = pd.read_csv(uploaded_file, sep="\t", header=None)
            df.columns = ["text"]

        elif uploaded_file.name.endswith(".pdf"):
            import pdfplumber
            with pdfplumber.open(uploaded_file) as pdf:
                texts = [page.extract_text() for page in pdf.pages if page.extract_text()]
            df = pd.DataFrame({"text": texts})

        else:
            st.error("نوع الملف غير مدعوم")
            st.stop()


        # --------------------------------
        st.success("تم رفع البيانات بنجاح")
        st.info(f"عدد الصفوف: {df.shape[0]} | عدد الأعمدة: {df.shape[1]}")
        st.subheader("معاينة البيانات")
        st.write(df.head())

        # --------------------------------
        numeric_cols = df.select_dtypes(include=["int", "float"]).columns.tolist()

        if len(numeric_cols) < 2 and analysis_type != "إحصاءات وصفية":
          st.warning("الملف لا يحتوي على أعمدة رقمية كافية للتحليلات المتقدمة مثل KMeans أو Regression أو Classification")
          st.stop()

        # تحويل إلى Spark DataFrame فقط إذا هناك أعمدة رقمية
        if numeric_cols:
          sdf = spark.createDataFrame(df)
          assembler = VectorAssembler(inputCols=numeric_cols[:-1], outputCol="features")
          data = assembler.transform(sdf)
          start_time = time.time()
        # ================================
        # اختيار العمود المستهدف في Sidebar مع session_state
        if analysis_type != "إحصاءات وصفية" and numeric_cols:
          st.selectbox(
             "اختر العمود المستهدف (Target Column)",
             numeric_cols,
             index=0,
             key='target_col'  # القيمة تحفظ نفسها تلقائيًا في st.session_state
          )

          target_col = st.session_state.get('target_col', None)
          if target_col is None:
            st.warning("يرجى اختيار العمود المستهدف للمتابعة")
            st.stop()

          feature_cols = [c for c in numeric_cols if c != target_col]

        # ================================
        # تنفيذ التحليل عند الضغط على زر التشغيل
        if run_btn:
          start_time = time.time()

          # -----------------------------
          # Descriptive Statistics
          if analysis_type == "إحصاءات وصفية":
            st.subheader("📊 الإحصاءات الوصفية")
            desc = df.describe().transpose()
            desc['median'] = df.median(numeric_only=True)
            st.dataframe(desc)
            filename = f"{RESULTS_DIR}/descriptive_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            desc.to_csv(filename, index=True)

          # -----------------------------
          # Linear Regression
          elif analysis_type == "Linear Regression":
             st.subheader("📈 Linear Regression")
             sdf = spark.createDataFrame(df)
             assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
             data = assembler.transform(sdf)

             lr = LinearRegression(featuresCol="features", labelCol=target_col)
             model = lr.fit(data)
             coeffs = list(model.coefficients)
             result = pd.DataFrame({
                "Feature": feature_cols,
                "Coefficient": coeffs,
                "Interpretation": [
                    f"Feature: {f} (زيادة هذه الميزة {'تزيد' if c>0 else 'تقلل'} القيمة المستهدفة)"
                    for f,c in zip(feature_cols, coeffs)
                ]
             })
             st.dataframe(result)
             st.write("Intercept:", model.intercept)
             filename = f"{RESULTS_DIR}/linear_regression_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
             result.to_csv(filename, index=False)

          # -----------------------------
          # KMeans Clustering
          elif analysis_type == "KMeans Clustering":
             st.subheader("📌 KMeans Clustering")
             sdf = spark.createDataFrame(df)
             assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
             data = assembler.transform(sdf)

             kmeans = KMeans(k=k_clusters, seed=1, featuresCol="features", predictionCol="prediction")
             model = kmeans.fit(data)
             predictions = model.transform(data)

             from pyspark.sql.functions import count, avg
             agg_exprs = [avg(c).alias(f"avg_{c}") for c in feature_cols]
             cluster_summary = predictions.groupBy("prediction").agg(count("*").alias("count"), *agg_exprs).withColumnRenamed("prediction","Cluster")
             st.dataframe(cluster_summary.toPandas())
             summary_filename = f"{RESULTS_DIR}/kmeans_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
             cluster_summary.toPandas().to_csv(summary_filename, index=False)

          # -----------------------------
          # Classification Models
          elif analysis_type in ["Logistic Regression", "Decision Tree Classification", "Random Forest Classification"]:
             st.subheader(f"📊 {analysis_type} (Binary)")
             sdf = spark.createDataFrame(df)
             assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
             mean_val = sdf.select(target_col).groupBy().mean().collect()[0][0]
             sdf = sdf.withColumn("label", when(col(target_col) > mean_val, 1).otherwise(0))
             data_model = assembler.transform(sdf)

             if analysis_type == "Logistic Regression":
                 model = LogisticRegression(featuresCol="features", labelCol="label").fit(data_model)
             elif analysis_type == "Decision Tree Classification":
                 model = DecisionTreeClassifier(featuresCol="features", labelCol="label").fit(data_model)
             else:
                 model = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=10).fit(data_model)
             from pyspark.sql.functions import udf
             from pyspark.sql.types import FloatType

             get_prob_tree = udf(
                lambda v: float(v.values[1]) if len(v.values) > 1 else 0.0,
                FloatType()
               )

             predictions = model.transform(data_model)
             get_prob = udf(lambda v: float(v[1]), FloatType())
             if analysis_type == "Logistic Regression":
                predictions = predictions.withColumn("prob_class1", get_prob(col("probability")))
             else:
                predictions = predictions.withColumn("prob_class1", get_prob_tree(col("probability")))

             result_df = predictions.select("label", "prediction", "prob_class1").toPandas()
             result_df.insert(0, target_col, df[target_col].values)
             result_df['Correct'] = result_df.apply(lambda row: '✅' if row['label']==row['prediction'] else '❌', axis=1)
             result_df['Interpretation'] = result_df.apply(
                lambda row: f"النموذج توقع {row['prediction']} مع احتمالية {row['prob_class1']:.2f} للفئة 1", axis=1
             )
             st.dataframe(result_df.head(20))
             filename = f"{RESULTS_DIR}/{analysis_type.replace(' ','_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
             result_df.to_csv(filename, index=False)

          # -----------------------------
          # Execution time
          end_time = time.time()
          execution_time = end_time - start_time
          st.success(f"⏱ زمن التنفيذ: {execution_time:.2f} ثانية")

          # ----------------------------
          # Performance Metrics: Speedup & Efficiency
          baseline_key = f"{analysis_type}_baseline"

          if st.session_state.get('new_file_uploaded', True):
             st.session_state[baseline_key] = execution_time
             st.session_state['new_file_uploaded'] = False

          baseline_time = st.session_state.get(baseline_key, execution_time)
          speedup = baseline_time / execution_time if execution_time > 0 else 1
          efficiency = speedup / cores_choice if cores_choice > 0 else 1

          st.subheader("⚡ أداء المعالجة")
          st.write(f"- **Executors/Cores:** {cores_choice}")
          st.write(f"- **Speedup:** {speedup:.2f}")
          st.write(f"- **Efficiency:** {efficiency:.2f}")

# ================================
elif uploaded_file is None:
    st.warning("يرجى رفع ملف بيانات للبدء")
