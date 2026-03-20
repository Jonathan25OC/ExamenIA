import random

### Definición de la clase Perceptron ###
class Perceptron:

    def __init__(self):
        ### Inicializa pesos y bias con valores aleatorios entre -1 y 1 ###
        self.w1 = random.uniform(-1,1)
        self.w2 = random.uniform(-1,1)
        self.bias = random.uniform(-1,1)

    def prediccion(self, x1, x2):
        resultado = self.w1 * x1 + self.w2 * x2 + self.bias
        return 1 if resultado >= 0 else 0
        
    def train(self, tabla, rango_de_aprendizaje=0.1, generaciones=20):
        print("Pesos iniciales:")
        print("w1:", round(self.w1,2),
              "w2:", round(self.w2,2),
              "bias:", round(self.bias,2))

        for generacion in range(generaciones):
            for x1, x2, y_real in tabla:
                y_pred = self.prediccion(x1, x2) ## Predice el resultado usando los pesos actuales ##
                error = y_real - y_pred

                self.w1 += rango_de_aprendizaje * error * x1
                self.w2 += rango_de_aprendizaje * error * x2
                self.bias += rango_de_aprendizaje * error 

            print(f"Generación {generacion+1}: "
                  f"w1={round(self.w1,2)} "
                  f"w2={round(self.w2,2)} "
                  f"bias={round(self.bias,2)}")


def prueba(perceptron, tabla):
    print("\nResultados finales:")
    for x1, x2, _ in tabla:
        resultado = perceptron.prediccion(x1, x2)
        print(f"{x1} NAND {x2} = {resultado}")

# Tabla de entrenamiento con valores NAND
def main():
    tablaNAND = [
        (0,0,1),
        (0,1,1),
        (1,0,1),
        (1,1,0)
    ]

    perceptron = Perceptron()
    rango_de_aprendizaje = 0.1

    perceptron.train(tablaNAND, rango_de_aprendizaje, generaciones=200)
    prueba(perceptron, tablaNAND)


if __name__ == "__main__":
    main()