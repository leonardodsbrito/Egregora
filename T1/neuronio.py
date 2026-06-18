import random

class Neuronio:
    def __init__ (self, num_inputs):

        # Lista de pesos para cada entrada
        self.weights = [random.uniform(-1.0, 1.0) for _ in range(num_inputs)]
        #self.weights = [random.gauss(0.0, 0.1) for _ in range(num_inputs)]

        # Constante somada ao produto escalar da entrada . pesos
        # Ajuda a ajustar a função de ativação aos dados de entrada
        self.bias = random.uniform(-1.0, 1.0);
        #self.bias = 0.0

    # Função degrau de ativação
    def step_activation_function(self, z):
        # Função escolhida com base no dataset que possui:
        # entrada x, entrada y, classificação binária

        if z >= 0:
            return 1
        else:
            return 0
        
    def calc_output(self, inputs):
        # Output = (Inputs * Weights) + Bias

        # Verificação se ambos vetores possuem mesma dimensão
        if len(inputs) != len(self.weights):
            raise ValueError("Tamanho de vetores incompatíveis para multiplicação")
        
        # Cálculo
        z = self.bias
        for i in range(len(inputs)):

            z += (inputs[i] * self.weights[i])

        # Passando a saída pela função de ativação
        output = self.step_activation_function(z)

        return output