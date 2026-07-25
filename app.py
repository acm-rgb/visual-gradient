import streamlit as st

st.title("Laboratório de Gradiente Descendente")

# Dados de treino: 3 apartamentos onde NÃO existe reta perfeita
# (50->300 e 90->500 até bateriam numa reta, mas 70->400 quebra o ajuste exato)
m2 = [50, 70, 90]
preco_real = [300, 400, 500]

# Parâmetros do modelo
w = 0.0
b = 0.0

# Hiperparâmetros
alpha = 0.00001
passos = 10000

for i in range(passos):
    # 1. Previsão do modelo para cada apartamento
    pred = [w * x + b for x in m2]

    # 2. Erro quadrático médio (MSE) — para acompanhar o treino
    erro = sum((p - r) ** 2 for p, r in zip(pred, preco_real)) / len(m2)

    # 3. Derivadas parciais:
    #    dL/dw = média de 2 * (pred - real) * x   -> multiplicado por x!
    #    dL/db = média de 2 * (pred - real)        -> sem multiplicar por nada
    grad_w = 2 * sum((p - r) * x for p, r, x in zip(pred, preco_real, m2)) / len(m2)
    grad_b = 2 * sum((p - r) for p, r in zip(pred, preco_real)) / len(m2)

    # 4. Atualização SIMULTÂNEA de w e b (nunca atualizar um de cada vez)
    w = w - alpha * grad_w
    b = b - alpha * grad_b

    if i % 1000 == 0:
        print(f"passo {i}: w = {w:.4f}, b = {b:.4f}, erro = {erro:.2f}")

print("\nResultado final:")
print(f"w final: {w:.4f}")
print(f"b final: {b:.4f}")

print("\nObservação: repare que 'b' converge bem mais devagar que 'w'.")
print("Isso acontece porque grad_w é multiplicado por x (dezenas),")
print("enquanto grad_b não é multiplicado por nada. Mesmo alpha,")
print("gradientes em escalas diferentes -> passos desproporcionais.")
print("Esse é o problema que o Módulo 3 (normalização) resolve.")