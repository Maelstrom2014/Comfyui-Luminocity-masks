# THIS is just arbitrary module with some code, main module knows NOTN about it

def doit():
    a2 = A2()
    print("I am imp 3, now I have a class %s" % str(a2))


class Sobaka:
    def __init__(self):
        self.a2 = 11


class Bobr:
    def __init__(self):
        self.a2 = 11
        self.b2 = 21
        self.the_actual_code_of_the_kurva_function = None  # here will lie pointer to function (block of code)

    def kurva(self, params):
        the_func_ptr = self.the_actual_code_of_the_kurva_function
        the_bobr = self
        return the_func_ptr(the_bobr, params)  # here the code is invoked, pass MYSELF to the the_func_ptr as parameter

    def __repr__(self):
        return 'a2=%s b2=%s' % (self.a2, self.b2)
