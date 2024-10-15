import os


# THIS IS MAIN module
# allows dynamic code execution.
# to reimport module, use:
#
#     import imp
#     imp.reload(package)
#

class bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


os
a = 11
bb = {'a': 1, 'b': 2}


def newf():
    print('I was born to b wild')


def readfile(path):
    with open(path, 'r') as f:
        return "\n".join(f.readlines())


def prf(path):
    print(readfile(path))


class A:
    def __init__(self):
        self.a = 1
        self.b = 1

    def method_of_mayhem(self):
        print(1)

    def __repr__(self):
        return 'a=%s b=%s' % (self.a, self.b)


print("id in main prg: %s" % id(bb))
print('main program pid=%s' % os.getgid())

aa = A()
i = 1

# code = """print('id in 2nd prg %s' % aa)"""
# eval(code)

from Animals import Bobr
import BobrBehaviors
import imp


class Menu:
    def __init__(self):
        self.bobr = Bobr()
        self.bobr.the_actual_code_of_the_kurva_function = BobrBehaviors.bobr_barks

    def method_click_item_bobr(self):
        print("Bobr said: %s " % self.bobr.kurva())

    # call this to reload implementation of bobr.kurva
    def _mega_reload(self):
        # reload module
        imp.reload(BobrBehaviors)

        # module reloaded, now BobrMutant.smth_with_bobr is  the new code
        # set the new code to the
        self.bobr.the_actual_code_of_the_kurva_function = BobrBehaviors.bobr_barks

    def method_click_item_reload(self):
        self._mega_reload()


# PRECONDITION 1: parent will only know class name Menu

# ---------------- START now the parent system runs
menu = Menu()


# PRECONDITION 2: this code is called by system above when you click on menu
def click_item_bobr():
    menu.method_click_item_reload()
    menu.method_click_item_bobr()


def click_item_reload():
    menu.method_click_item_reload()


# ---------------- END now the parent system runs


while True:
    try:
        print(bcolors.OKGREEN, end='')
        code = input("Your code:")
        print(bcolors.OKBLUE + 'code 2 exec %s ' % code)
        print(bcolors.WARNING, end='')
        exec(code)
        print(bcolors.WARNING, end='')
        print(bcolors.OKGREEN, end='')
    except Exception as e:
        print('kurwa bobr: %s' % e)
