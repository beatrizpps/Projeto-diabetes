import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import plotly.express as px

st.set_page_config(
    page_title="ML Saúde - Diabetes",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("Sistema Inteligente de Monitoramento de Diabetes")

st.markdown("""
### Contexto Médico
O diabetes é uma doença crônica que afeta a forma como o corpo processa a glicose.  
Monitorar fatores de risco ajuda a prevenir complicações.

### Solução
Este projeto, desenvolvido por mim, Beatriz. Apresenta um sistema inteligente de análise de indicadores de saúde, com o objetivo de:

- Monitorar e interpretar sinais clínicos importantes de pacientes com diabetes  
- Estimar a progressão da doença ao longo do tempo  
- Identificar grupos de pacientes com características semelhantes  
- Apoiar médicos e pacientes na tomada de decisões preventivas e de acompanhamento
""")

@st.cache_data
def load_data():
    data = load_diabetes()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['Progressão'] = data.target

    # Dicionário de tradução e explicação das colunas
    traducao_colunas = {
        'age': ('Idade (aproximada)', 'Idade do paciente (em anos, estimada)'),
        'sex': ('Sexo', 'Sexo do paciente (0 = feminino, 1 = masculino)'),
        'bmi': ('IMC', 'Índice de Massa Corporal'),
        'bp': ('Pressão Arterial', 'Média da pressão arterial'),
        's1': ('Colesterol LDL', 'Colesterol ruim (LDL)'),
        's2': ('Colesterol HDL', 'Colesterol bom (HDL)'),
        's3': ('Colesterol Total', 'Colesterol total no sangue'),
        's4': ('Triglicerídeos', 'Triglicerídeos no sangue'),
        's5': ('Glicose', 'Glicose no sangue'),
        's6': ('Outros Fatores', 'Outros indicadores laboratoriais')
    }

    df_traduzido = df.copy()
    df_traduzido.rename(columns={k: v[0] for k, v in traducao_colunas.items()}, inplace=True)
    
    return df, df_traduzido, traducao_colunas

df, df_traduzido, traducao_colunas = load_data()

st.markdown("---")
st.header("1. Visão Geral dos Dados")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total de Pacientes", len(df))
with col2:
    st.metric("Média da Progressão do Diabetes", f"{df['Progressão'].mean():.1f}")
with col3:
    st.metric("Número de Indicadores", len(df.columns)-1)

st.subheader("Amostra dos Dados")
st.write("⚠️ Os dados de idade, sexo e indicadores estão normalizados pelo sklearn. Valores próximos de 0 são médias, valores positivos ou negativos representam desvios da média.")
st.dataframe(df_traduzido.head(10))

st.markdown("---")
st.header("2. Análise Exploratória dos Dados (EDA)")

# Estatísticas resumidas
st.subheader("Resumo Estatístico")
stats = df_traduzido.describe().transpose()
stats = stats.rename(columns={
    'count': 'Contagem',
    'mean': 'Média',
    'std': 'Desvio Padrão',
    'min': 'Mínimo',
    '25%': '1º Quartil',
    '50%': 'Mediana',
    '75%': '3º Quartil',
    'max': 'Máximo'
})
stats['Observação'] = [
    f"Valores típicos para {col}" for col in stats.index
]
st.dataframe(stats.round(2))

# Gráfico de correlação
st.subheader("Matriz de Correlação")
corr = df_traduzido.corr()
fig_corr = px.imshow(
    corr,
    text_auto=True,
    aspect="auto",
    title="Correlação entre Indicadores",
    color_continuous_scale='RdBu_r'
)
st.plotly_chart(fig_corr, use_container_width=True)

st.markdown("---")
st.header("3. Treinamento de Modelos Supervisionados")

st.subheader("Configurações")
test_size = st.slider("Tamanho do conjunto de teste", 0.1, 0.4, 0.2, 0.05)

X = df.drop('Progressão', axis=1)
y = df['Progressão']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

# Modelos
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# Função de métricas
def metricas_regressao(y_true, y_pred, nome_modelo):
    return {
        'Modelo': nome_modelo,
        'RMSE': mean_squared_error(y_true, y_pred) ** 0.5,
        'R2': r2_score(y_true, y_pred),
        'MAE': mean_absolute_error(y_true, y_pred)
    }

metricas_lr = metricas_regressao(y_test, lr_pred, 'Regressão Linear')
metricas_rf = metricas_regressao(y_test, rf_pred, 'Random Forest')

df_metricas = pd.DataFrame([metricas_lr, metricas_rf])
st.subheader("Comparação de Modelos")
st.dataframe(df_metricas.round(2))

# Gráfico comparativo
fig_comp = px.bar(
    df_metricas.melt(id_vars='Modelo', var_name='Métrica', value_name='Valor'),
    x='Métrica', y='Valor', color='Modelo',
    title="Comparação de Métricas dos Modelos",
    barmode='group'
)
st.plotly_chart(fig_comp, use_container_width=True)

st.markdown("---")
st.header("4. Agrupamento de Pacientes (Clusters Não Supervisionados)")

n_clusters = st.slider("Número de Grupos de Pacientes", 2, 6, 3)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

df_clustered = df_traduzido.copy()
df_clustered['Grupo'] = [f'Grupo {i+1}' for i in clusters]

# Qualidade do cluster
silhouette_avg = silhouette_score(X_scaled, clusters)
st.metric("Nota de Qualidade dos Grupos", f"{silhouette_avg:.2f}")

# PCA para visualização
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df_pca = pd.DataFrame({
    'PC1': X_pca[:, 0],
    'PC2': X_pca[:, 1],
    'Grupo': df_clustered['Grupo'],
    'Progressão': df_clustered['Progressão']
})

fig_pca = px.scatter(
    df_pca, x='PC1', y='PC2', color='Grupo',
    size='Progressão', hover_data=['Progressão'],
    title="Visualização dos Grupos de Pacientes"
)
st.plotly_chart(fig_pca, use_container_width=True)

st.subheader("Características Médias por Grupo")
features_analise = df_traduzido.drop('Progressão', axis=1).columns
cluster_profiles = df_clustered.groupby('Grupo')[features_analise].mean()
st.dataframe(cluster_profiles.round(2))

st.success("""
**Interpretação Médica:**
- Cada grupo representa um perfil de paciente diferente
- Pacientes com progressão maior podem precisar de acompanhamento mais intenso
- Médicos podem identificar rapidamente quais pacientes apresentam maior risco
""")
