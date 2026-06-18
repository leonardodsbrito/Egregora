from rede import RedeNeural

def read_file(file_path):
    dataset = []

    try:
        with open(file_path, "r") as file:
            # Linha por linha do arquivo, evitando carregar tudo em RAM
            for line in file:
                line = line.strip()

                if not line:
                    continue

                columns = line.split(",")
                x = float(columns[0])
                y = float(columns[1])
                label = int(columns[2])

                dataset.append({
                    'inputs': [ x , y ],
                    'expected': label
                })

    except FileNotFoundError:
        printf(f"O arquivo {file_path} não foi encontrado.")

    return dataset

def main():
    data = read_file("DataSet.txt")


    if data:

        network = RedeNeural(num_inputs=2)
        #print(f"Rede: {network}\n")

        my_predictions = network.inference(data)
        #print(f"Resultados previstos: {my_predictions}\n")


        total_error_abs, mean_error_abs = network.absolute_error(data, my_predictions)
        total_error_sq, mean_error_sq = network.squared_error(data, my_predictions)

        print("==== RESULTADOS DA INFERÊNCIA ====\n")
        print(f"Erro Total Absoluto: {total_error_abs}")
        print(f"Erro Médio Absoluto: {mean_error_abs}\n")
        print(f"Erro Total Quadrático: {total_error_sq}")
        print(f"Erro Médio Quadrático: {mean_error_sq}")

if __name__ == "__main__":
    main()

