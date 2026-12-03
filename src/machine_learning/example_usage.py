"""
Exemplos de uso do HeartDiseasePredictor

Execute este script para ver exemplos práticos de como usar a classe
"""

from predict import HeartDiseasePredictor


def main():
    """Demonstra diferentes formas de usar o preditor"""
    
    # Carregar o preditor
    predictor = HeartDiseasePredictor()
    
    print("\n" + "="*70)
    print("EXEMPLO DE USO DO PREDITOR")
    print("="*70)
    
    # Exemplo 1: Usando dicionário (mais fácil de ler)
    print("\n1. Predição com dicionário:")
    paciente1 = {
        'age': 63,
        'sex': 1,
        'cp': 1,
        'trestbps': 145,
        'chol': 233,
        'fbs': 1,
        'restecg': 2,
        'thalach': 150,
        'exang': 0,
        'oldpeak': 2.3,
        'slope': 3,
        'ca': 0,
        'thal': 6
    }
    
    resultado1 = predictor.predict(paciente1)
    print(f"Resultado: {resultado1['resultado']}")
    print(f"Probabilidade de doença: {resultado1['probabilidade_com_doenca']:.2%}")
    print(f"Confiança: {resultado1['confianca']:.2%}")
    
    # Exemplo 2: Usando lista (na ordem das features)
    print("\n2. Predição com lista:")
    paciente2 = [67, 1, 4, 160, 286, 0, 2, 108, 1, 1.5, 2, 3, 3]
    
    resultado2 = predictor.predict(paciente2)
    print(f"Resultado: {resultado2['resultado']}")
    print(f"Probabilidade de doença: {resultado2['probabilidade_com_doenca']:.2%}")
    print(f"Confiança: {resultado2['confianca']:.2%}")
    
    # Exemplo 3: Predição em lote
    print("\n3. Predição em lote (múltiplos pacientes):")
    pacientes = [
        {'age': 62, 'sex': 0, 'cp': 4, 'trestbps': 140, 'chol': 268, 'fbs': 0,
         'restecg': 2, 'thalach': 160, 'exang': 0, 'oldpeak': 3.6, 'slope': 3, 'ca': 2, 'thal': 3},
        {'age': 41, 'sex': 0, 'cp': 2, 'trestbps': 130, 'chol': 204, 'fbs': 0,
         'restecg': 2, 'thalach': 172, 'exang': 0, 'oldpeak': 1.4, 'slope': 1, 'ca': 0, 'thal': 3},
    ]
    
    resultados = predictor.predict_batch(pacientes)
    for i, res in enumerate(resultados, 1):
        print(f"\nPaciente {i}: {res['resultado']} (Prob: {res['probabilidade_com_doenca']:.2%})")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
