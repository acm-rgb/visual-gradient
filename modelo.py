def treinar(tamanho_metro2, preco_real, alpha, passos):
    weight = 0.0
    bias = 0.0
    history = []

    for i in range(passos):
        pred = [weight * x + bias for x in tamanho_metro2]
        erro = sum((p - r) ** 2 for p, r in zip(pred, preco_real)) / len(tamanho_metro2)
        
        gradient_weight = 2 * sum((p - r) * x for p, r, x in zip(pred, preco_real, tamanho_metro2)) / len(tamanho_metro2)
        gradient_bias = 2 * sum((p - r) for p, r in zip(pred, preco_real)) / len(tamanho_metro2)

        history.append((weight, bias, erro))

        weight = weight - alpha * gradient_weight
        bias = bias - alpha * gradient_bias

    return history