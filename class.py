class A:
    def __init__(self, a):
        self.a = a

    def __call__(self):
        print("Đây là lớp A")
        return self.forward()
    
    def forward(self):
        return self.a * self.a

class B(A):
    def __init__(self, a, b):
        super().__init__(a)
        self.b = b 

    def forward(self):
        return self.a * self.a + self.b

def main():
    x = int(input())
    y = int(input())

    obj = B(x, y)
    print(obj())


if __name__ == "__main__":
    main()