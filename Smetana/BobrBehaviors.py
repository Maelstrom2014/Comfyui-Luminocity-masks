# CHANGE hot swap code HERE
def bobr_barks(bobr):
	bobr.a2 += 1
	bobr.b2 += 1
	bobr.a3 = 400
	return '%s %s %s' % (bobr.a2, bobr.b2, bobr.a3)
