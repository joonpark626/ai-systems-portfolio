from engine import Value
import random

class Neuron:

    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):

        # w * x + b
        # print(list(zip(self.w, x)))
        act = sum(wi*xi for wi, xi in zip(self.w, x)) + self.b
        out = act.tanh()
        return out

    def parameters(self):
        return self.w + [self.b]


class Layer :

    def  __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self) :
        return [p for n in self.neurons for p in n.parameters()]


class MLP :

    def __init__(self, nin, nouts) :
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]

    def __call__(self, x) :
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for n in self.layers for p in n.parameters()]
        
m = MLP(3, [4,4,1])
print(m([2.0, 3.0, -1.0]))
print(len(m.parameters()))