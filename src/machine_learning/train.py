"""
Script de treinamento do modelo de ML
Treina e salva os modelos para uso pela API e Spark
"""

import pandas as pd
from ucimlrepo import fetch_ucirepo
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import urllib.error
import time


def load_heart_disease_data():
    """
    Carrega dados do UCI com retry automático.
    Falha após 5 tentativas.
    """
    max_retries = 5
    retry_delay = 2  # segundos
    
    for attempt in range(1, max_retries + 1):
        try:
            print(f"   Tentativa {attempt}/{max_retries} - Conectando ao UCI ML Repository...")
            heart_disease = fetch_ucirepo(id=45)
            X = heart_disease.data.features  # type: ignore
            y = heart_disease.data.targets  # type: ignore
            print("   Dados carregados do UCI com sucesso!")
            return X, y
        except (urllib.error.HTTPError, urllib.error.URLError, ConnectionError) as e:
            print(f"   Erro na tentativa {attempt}: {str(e)}")
            
            if attempt < max_retries:
                print(f"   Aguardando {retry_delay}s antes de tentar novamente...")
                time.sleep(retry_delay)
    
    raise RuntimeError(f"Não foi possível obter o dataset UCI após {max_retries} tentativas")


def train_and_save_model():
    """Função principal para treinar e salvar o modelo"""
    
    print("Iniciando treinamento do modelo...")
    
    # 1. Carregar dados
    print("\nCarregando dados do UCI...")
    X, y = load_heart_disease_data()
    
    print(f"Dados carregados: {X.shape[0]} pacientes, {X.shape[1]} features")
    
    # 2. Limpeza básica
    print("\nLimpeza dos dados...")
    # Converter target para binário (0 = sem doença, 1-4 = com doença)
    y_binary = (y['num'] > 0).astype(int)
    
    # Remover linhas com valores missing
    mask = ~(X.isnull().any(axis=1))
    X_clean = X[mask]
    y_clean = y_binary[mask]
    
    print(f"Dados limpos: {X_clean.shape[0]} pacientes")
    print(f"   Distribuição: {y_clean.value_counts().to_dict()}")
    
    # 3. Split train/test
    print("\nDividindo dados (80% treino, 20% teste)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y_clean, test_size=0.2, random_state=42, stratify=y_clean
    )
    
    print(f"   Treino: {X_train.shape[0]} pacientes")
    print(f"   Teste:  {X_test.shape[0]} pacientes")
    
    # 4. Normalização
    print("\nNormalizando features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 5. Treinar modelos
    print("\nTreinando modelos...")
    
    # Random Forest
    print("   Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    rf_model.fit(X_train_scaled, y_train)
    rf_pred = rf_model.predict(X_test_scaled)
    rf_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_auc = roc_auc_score(y_test, rf_proba)
    
    print(f"      Accuracy: {rf_acc:.4f}")
    print(f"      ROC AUC:  {rf_auc:.4f}")
    
    # Logistic Regression
    print("   Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_scaled, y_train)
    lr_pred = lr_model.predict(X_test_scaled)
    lr_proba = lr_model.predict_proba(X_test_scaled)[:, 1]
    lr_acc = accuracy_score(y_test, lr_pred)
    lr_auc = roc_auc_score(y_test, lr_proba)
    
    print(f"      Accuracy: {lr_acc:.4f}")
    print(f"      ROC AUC:  {lr_auc:.4f}")
    
    # 6. Selecionar melhor modelo
    print("\nSelecionando melhor modelo...")
    if rf_auc > lr_auc:
        best_model = rf_model
        best_name = "RandomForest"
        best_auc = rf_auc
        best_acc = rf_acc
    else:
        best_model = lr_model
        best_name = "LogisticRegression"
        best_auc = lr_auc
        best_acc = lr_acc
    
    print(f"   Melhor: {best_name}")
    print(f"   ROC AUC: {best_auc:.4f}")
    print(f"   Accuracy: {best_acc:.4f}")
    
    # 7. Salvar modelo
    print("\nSalvando modelo...")
    
    # Criar diretório models/ na raiz do projeto
    model_dir = Path(__file__).parent.parent.parent / 'models'
    model_dir.mkdir(exist_ok=True)
    
    # Salvar arquivos
    model_path = model_dir / 'heart_disease_model.pkl'
    scaler_path = model_dir / 'scaler.pkl'
    features_path = model_dir / 'feature_names.pkl'
    
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(X_train.columns.tolist(), features_path)
    
    print(f"   Modelo salvo: {model_path}")
    print(f"   Scaler salvo: {scaler_path}")
    print(f"   Features salvas: {features_path}")
    
    # 8. Relatório final
    print("\n" + "="*60)
    print("TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("="*60)
    print(f"Modelo: {best_name}")
    print(f"Accuracy: {best_acc:.2%}")
    print(f"ROC AUC: {best_auc:.2%}")
    print(f"Features: {len(X_train.columns)}")
    print("="*60)


if __name__ == "__main__":
    train_and_save_model()
