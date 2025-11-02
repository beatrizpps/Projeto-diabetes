Sistema Inteligente de Monitoramento de Diabetes

Sistema de Machine Learning para auxiliar no monitoramento do risco de progressão do diabetes, desenvolvido com Streamlit.

📋 Sobre o Projeto

O diabetes é uma doença crônica que afeta a forma como o corpo processa a glicose, podendo levar a complicações graves se não monitorado corretamente.

Este sistema utiliza Inteligência Artificial para:

Analisar indicadores de saúde de pacientes

Prever o risco de progressão do diabetes

Agrupar pacientes com perfis similares

Auxiliar médicos e pacientes na tomada de decisão

🎯 Funcionalidades
1. Visão Geral dos Dados

Métricas gerais do dataset

Amostra dos dados normalizados

Número de indicadores analisados

2. Análise Exploratória (EDA)

Tabela estatística traduzida para português

Matriz de correlação interativa

Gráficos comparativos entre indicadores

Insights clínicos relevantes

3. Modelos Preditivos (Aprendizagem Supervisionada)

Comparação entre Regressão Linear e Random Forest Regressor

Métricas completas: RMSE, R² e MAE

Gráfico comparativo de métricas

Interpretação do desempenho dos modelos

4. Agrupamento de Pacientes (Aprendizagem Não Supervisionada)

Clustering com K-Means

Análise da qualidade do cluster com Silhouette Score

Visualização PCA dos clusters

Características médias por grupo

Interpretação clínica dos perfis de pacientes

🛠️ Tecnologias Utilizadas

Python 3.8+

Streamlit - Interface web interativa

Pandas - Manipulação de dados

NumPy - Computação numérica

Scikit-learn - Machine Learning

Plotly - Visualizações interativas

Matplotlib/Seaborn - Gráficos estatísticos

📦 Instalação e Execução
1. Clone o repositório
git clone https://github.com/seu-usuario/projeto-ml-diabetes.git
cd projeto-ml-diabetes

2. Instale as dependências
pip install -r requirements.txt

3. Execute a aplicação
streamlit run app.py

4. Acesse no navegador
http://localhost:8501

📊 Dataset

O projeto utiliza o Diabetes Dataset do sklearn, que contém:

442 pacientes

10 indicadores de saúde (age, sex, BMI, pressão arterial e marcadores sanguíneos)

Variável alvo: Progressão do diabetes

Indicadores analisados:

Idade aproximada do paciente

Sexo

Índice de Massa Corporal (IMC)

Pressão arterial média

Colesterol LDL, HDL e total

Triglicerídeos

Glicose

Outros fatores laboratoriais

🔬 Metodologia
Análise Exploratória

Resumo Estatístico - Valores em português mais intuitivos (média, desvio padrão, quartis, mínimo e máximo)

Correlação entre variáveis - Identificação de indicadores mais relacionados à progressão

Visualização dos dados - Amostras e distribuição dos indicadores

Modelos de Machine Learning

Regressão Linear

Modelo simples e interpretável

Rápido treinamento

Bom para identificar relações lineares

Random Forest Regressor

Modelo robusto

Melhor desempenho em relação a relações não lineares

Menos sensível a outliers

Clustering

Preparação dos dados - Padronização com StandardScaler

K-Means - Agrupamento de pacientes em perfis similares

Silhouette Score - Avaliação da qualidade do agrupamento

PCA - Visualização bidimensional dos clusters

📈 Resultados
Modelos Supervisionados

RMSE: Baixo para Random Forest (predição precisa)

R²: Mostra quão bem os indicadores explicam a progressão

MAE: Média de erro interpretável em unidades do alvo

Clustering

Silhouette Score: Indica boa separação dos grupos

Grupos identificados: Diferentes perfis de risco

Interpretação clínica:

Grupo de baixo risco

Grupo de risco moderado

Grupo de alto risco

🏥 Aplicações Clínicas
Para Médicos

Identificação rápida de pacientes com maior risco

Planejamento de acompanhamento personalizado

Suporte em decisões preventivas

Para Pacientes

Visualização do risco de progressão

Orientação para cuidados preventivos

⚠️ Limitações e Considerações

Ferramenta de apoio; não substitui avaliação médica profissional

Resultados dependem do dataset específico

Não deve ser usado como única base para decisões clínicas

🤝 Contribuições

Fork o projeto

Crie uma branch para sua feature (git checkout -b feature/NovaFeature)

Commit suas alterações (git commit -m 'Adiciona nova feature')

Push para sua branch (git push origin feature/NovaFeature)

Abra um Pull Request

