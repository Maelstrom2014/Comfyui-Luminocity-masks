counter1 = 0


def func1():
    global counter1
    counter1 += 1
    print("func 1 called %s time" % counter1)


counter2 = 0


def func2():
    global counter2
    counter2 += 1
    print("func 2 called %s time" % counter2)


i = 1
func_ptr = func1

print("Call func1 function via the func_ptr:")
func_ptr()

print()

func_ptr = func2
print("Call func2 function:")
func_ptr()

## THIS CODE print source of the func2, IF the func2 IS FUNCTION POINTER
# import inspect
#
# lines = inspect.getsource(func2)
# print(lines)
