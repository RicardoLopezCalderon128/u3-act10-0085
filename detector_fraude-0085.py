
# ==========================================
# ALUMNO: Ricardo Lopez
# NC: 0085
# EJERCICIO No. 32
# CLASIFICACION DE TUMORES MAMARIOS POR BIOPSIA CELULAR
# ==========================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

print("Ricardo Lopez 0085")

# ==========================================
# 1. CREAR CARPETA DE DATOS
# ==========================================

os.makedirs("datos", exist_ok=True)

# ==========================================
# 2. DATOS DE BIOPSIAS CELULARES
# ==========================================

datos_biopsia = {
    "Muestra_ID": [f"BIO-{i:03d}" for i in range(1, 13)],

    "Radio_Nucleo_um": [
        11.2, 12.0, 22.5, 24.0,
        11.5, 10.8, 12.2, 11.0,
        23.0, 25.1, 21.8, 23.5
    ],

    "Irregularidad_Borde": [
        0.12, 0.15, 0.68, 0.75,
        0.13, 0.11, 0.16, 0.14,
        0.70, 0.78, 0.65, 0.72
    ],

    "Etiqueta": [
        0, 0, 1, 1,
        -1, -1, -1, -1,
        -1, -1, -1, -1
    ]
}

df = pd.DataFrame(datos_biopsia)

# Guardar datos originales en CSV
df.to_csv("datos/biopsias.csv", index=False)

print("\n--- DATOS ORIGINALES DE BIOPSIAS ---")
print(df)

# ==========================================
# 3. RESUMEN DE ETIQUETAS INICIALES
# ==========================================

print("\n--- RESUMEN DE ETIQUETAS INICIALES ---")

resumen = df["Etiqueta"].value_counts().rename({
    -1: "Sin Etiquetar (-1)",
    0: "Benigno (0)",
    1: "Maligno (1)"
})

print(resumen)

# ==========================================
# 4. SELECCIONAR VARIABLES
# ==========================================

X = df[
    [
        "Radio_Nucleo_um",
        "Irregularidad_Borde"
    ]
]

y_semi = df["Etiqueta"]

# ==========================================
# 5. ESTANDARIZAR LOS DATOS
# ==========================================

scaler = StandardScaler()

X_escalado = scaler.fit_transform(X)

# ==========================================
# 6. DEFINIR EL ALGORITMO BASE
# ==========================================

modelo_base = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# ==========================================
# 7. MODELO SEMISUPERVISADO
# ==========================================

modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# Entrenar el modelo con las muestras etiquetadas
# y las muestras sin etiquetar

modelo_semisupervisado.fit(
    X_escalado,
    y_semi
)

# ==========================================
# 8. OBTENER PREDICCIONES FINALES
# ==========================================

df["Prediccion_Final"] = modelo_semisupervisado.predict(
    X_escalado
)

# Convertir los numeros en categorias
df["Estado_Final"] = df["Prediccion_Final"].map({
    0: "Benigno",
    1: "Maligno"
})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")

print(df["Estado_Final"].value_counts())

# ==========================================
# 9. MOSTRAR MUESTRAS CLASIFICADAS
# ==========================================

print("\n--- CLASIFICACION FINAL DE BIOPSIAS ---")

print(
    df[
        [
            "Muestra_ID",
            "Radio_Nucleo_um",
            "Irregularidad_Borde",
            "Etiqueta",
            "Prediccion_Final",
            "Estado_Final"
        ]
    ]
)

# Mostrar muestras malignas descubiertas
print("\n--- MUESTRAS MALIGNAS DESCUBIERTAS AUTOMATICAMENTE ---")

muestras_descubiertas = df.loc[
    (df["Etiqueta"] == -1) &
    (df["Prediccion_Final"] == 1)
]

print(muestras_descubiertas.head(5))

# ==========================================
# 10. GUARDAR RESULTADOS
# ==========================================

df.to_csv(
    "datos/biopsias_clasificadas.csv",
    index=False
)

# ==========================================
# 11. GRAFICAS COMPARATIVAS
# ==========================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

# ==========================================
# GRAFICA 1: DATOS INICIALES
# ==========================================

sns.scatterplot(
    data=df,
    x="Radio_Nucleo_um",
    y="Irregularidad_Borde",
    hue="Etiqueta",
    palette={
        -1: "lightgray",
        0: "dodgerblue",
        1: "crimson"
    },
    s=120,
    ax=axes[0]
)

axes[0].set_title(
    "1. Datos Iniciales de Biopsias",
    fontsize=13
)

axes[0].set_xlabel(
    "Radio del Nucleo (um)"
)

axes[0].set_ylabel(
    "Irregularidad del Borde"
)

axes[0].legend(
    title="Etiqueta Inicial"
)

axes[0].grid(
    True,
    linestyle="--",
    alpha=0.5
)

# ==========================================
# GRAFICA 2: RESULTADOS DEL MODELO
# ==========================================

sns.scatterplot(
    data=df,
    x="Radio_Nucleo_um",
    y="Irregularidad_Borde",
    hue="Estado_Final",
    hue_order=["Benigno", "Maligno"],
    palette={
        "Benigno": "dodgerblue",
        "Maligno": "crimson"
    },
    s=120,
    ax=axes[1]
)

axes[1].set_title(
    "2. Resultado de Clasificacion Semisupervisada",
    fontsize=13
)

axes[1].set_xlabel(
    "Radio del Nucleo (um)"
)

axes[1].set_ylabel(
    "Irregularidad del Borde"
)

axes[1].legend(
    title="Clasificacion Final"
)

axes[1].grid(
    True,
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

plt.show()

# ==========================================
# 12. FINALIZACION DEL PROGRAMA
# ==========================================

print("\nClasificacion terminada correctamente.")

print("Archivos guardados en la carpeta datos.")

print("------------------------------------------")
print("Ricardo Lopez")
print("NC: 0085")
print("EJERCICIO No. 32")
print("FIN DEL PROGRAMA")
print("------------------------------------------")
