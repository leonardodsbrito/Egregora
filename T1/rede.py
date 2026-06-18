from neuronio import Neuronio

class RedeNeural:

    def __init__ (self, num_inputs = 2):
        # Inicializa a rede com um neuronio de 2 entradas
        self.neuronio = Neuronio(num_inputs)

    def inference(self, dataset):
        # Uma lista que irá armazenar as respostas dos neurônios
        predictions = []

        for buffer in dataset:
            # Extraímos do dicionário montado as coordenadas do dataset
            xy_inputs = buffer["inputs"]

            account_result = self.neuronio.calc_output(xy_inputs)

            predictions.append(account_result)

        # Retornamos uma lista com os valores previstos
        return predictions
    
    def absolute_error(self, dataset, predictions):

        total_error = 0
        size_input = len(dataset)

        for i in range(size_input):

            real = dataset[i]["expected"]

            predicted = predictions[i]

            error = abs(predicted - real)

            total_error += error

        mean_error = total_error / size_input

        return total_error, mean_error

    def squared_error(self, dataset, predictions):

        total_error = 0
        size_input = len(dataset)

        for i in range(size_input):

            real = dataset[i]["expected"]

            predicted = predictions[i]

            error = (predicted - real) ** 2

            total_error += error

        mean_error = total_error / size_input

        return total_error, mean_error   