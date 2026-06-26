#! usr/bin/env python3

import numpy as np
from scipy.optimize import fsolve
import matplotlib.pyplot as plt

# Fix Parameters and constants
mu = 0.1
sigma = 0.1
r = 0.02
q = 0.1

g1r = np.sqrt((mu**2)/(sigma**4)  + (2*r)/(sigma**2) ) - mu/(sigma**2)
g2r = - np.sqrt((mu**2)/(sigma**4)  + (2*r)/(sigma**2) ) - mu/(sigma**2)
g1rq = np.sqrt((mu**2)/(sigma**4)  + (2*(r+q))/(sigma**2) ) - mu/(sigma**2)
g2rq =  - np.sqrt((mu**2)/(sigma**4)  + (2*(r+q))/(sigma**2) ) - mu/(sigma**2)

b_star_rq = np.log((g2rq**2)/(g1rq**2))/(g1rq - g2rq)
b_star_r = np.log((g2r**2)/(g1r**2))/(g1r - g2r)
print('b_star_rq: ', b_star_rq)
y_u = b_star_rq + mu*q/((r+q)*r)

psir = lambda x : np.exp(g1r*x)
psipr = lambda x : g1r*np.exp(g1r*x)
phir = lambda x : np.exp(g2r*x)
phipr = lambda x : g2r*np.exp(g2r*x)
psirq = lambda x : np.exp(g1rq*x)
psiprq = lambda x : g1rq*np.exp(g1rq*x)
phirq = lambda x : np.exp(g2rq*x)
phiprq = lambda x : g2rq*np.exp(g2rq*x)
delta = lambda x : psirq(x) - phirq(x)
deltap = lambda x : psiprq(x) - phiprq(x)
deltapp = lambda x : (g1rq**2)*psirq(x) - (g2rq**2)*phirq(x)
eta = lambda b, x : (psipr(b)*phir(x) - phipr(b)*psir(y))
etap = lambda b, x : (psipr(b)*phipr(x) - phipr(b)*psipr(x))
def Vrq(x):
	if (x >= b_star_rq): 
	 	return delta(b_star_rq)/deltap(b_star_rq) + x - b_star_rq
	else:
		return delta(x)/deltap(b_star_rq)

# Numerical computation of y_l
first_base = lambda x : ((g2r**2)/(g1r**2))*(deltap(x) - g1r*delta(x))/(deltap(x) - g2r*delta(x))
second_factor = lambda x : (g1r/(-g2r))*deltap(x) + g1r*delta(x)
eq_yl = lambda x : second_factor(x)*first_base(x)**(g1r/(g1r - g2r)) - deltap(b_star_rq)
y_l = fsolve(eq_yl, b_star_rq)[0]

##### constants Ci for y small

A = lambda b, x : np.array([
	[1,1,0,0],
	[0,0, psipr(b), phipr(b)],
	[psirq(x), phirq(x), -psir(x), -phir(x)],
	[psiprq(x), phiprq(x), -psipr(x), -phipr(x)],
	])
c = np.array([0,1,0,0]) 
#print(A(b_l, y))
#print(np.linalg.solve(A(b_l, y), c))

#### Case y <= y_l (y small)

num4 = lambda x :  (psiprq(x) - phiprq(x))*psir(x) - (psirq(x) - phirq(x))*psipr(x)
den4 = lambda b, x : (psirq(x) - phirq(x))*(psipr(b)*phipr(x) - phipr(b)*psipr(x)) - (psiprq(x) - phiprq(x))*(psipr(b)*phir(x) - phipr(b)*psir(x))
C4 = lambda b, x : num4(x)/den4(b,x)
num1 = lambda b, x : (psipr(b)*phipr(x) - phipr(b)*psipr(x))*psir(x) - (psipr(b)*phir(x) - phipr(b)*psir(x))*psipr(x)
den1 = lambda b, x : den4(b, x)*psipr(b)
C1 = lambda b, x : num1(b,x)/den1(b,x)
C2 = lambda b, x : -C1(b,x)
num3 = lambda b, x : phipr(b)*((psirq(x) - phirq(x))*psipr(x) - (psiprq(x) - phiprq(x))*psir(x)) + den4(b, x)
den3 = lambda b, x : den1(b,x)
C3 = lambda b, x : num3(b, x)/den3(b,x)
C4divC3 = lambda x : np.exp((g1r - g2r)*x)*((psirq(x)*(g1rq - g1r) + phirq(x)*(g1r - g2rq))/(psirq(x)*(g1rq - g2r) + phirq(x)*(g2r - g2rq)))
b_star_y = lambda x : np.log(C4divC3(x)*((g2r**2)/(g1r**2)))/(g1r - g2r)
Delta = lambda x : (np.log(psirq(x)*(g1rq - g1r) + phirq(x)*(g1r - g2rq)) - np.log(psirq(x)*(g1rq - g2r) + phirq(x)*(g2r - g2rq)) + 2*(np.log(-g2r) - np.log(g1r)))/(g1r - g2r)


#### Case y in (y_l, y_u) (y intermediate)

A2 = lambda b, x : np.array([
	[psirq(b),phirq(b),0,0],
	[psiprq(b), phiprq(b), 0,0],
	[psirq(y), phirq(y), -psir(y), -phir(y)],
	[psiprq(y), phiprq(y), -psipr(y), -phipr(y)],
	])
c2 = lambda b : np.array([Vrq(b),1,0,0]) 
#print(A2(b_l, y), c2(b_l))
#E_num = np.linalg.solve(A2(b_l, y), c2(b_l))
E1 = lambda b : (phirq(b) - phiprq(b)*Vrq(b))/(psiprq(b)*phirq(b) - psirq(b)*phiprq(b))
E2 = lambda b : (psiprq(b)*Vrq(b) - psirq(b))/(psiprq(b)*phirq(b) - psirq(b)*phiprq(b))
E3 = lambda b,x : (E1(b)*(phir(x)*psiprq(x) - phipr(x)*psirq(x)) + E2(b)*(phir(x)*phiprq(x) - phipr(x)*phirq(x)))/(phir(x)*psipr(x) - phipr(x)*psir(x))
E4 = lambda b,x : (E1(b)*(psipr(x)*psirq(x) - psir(x)*psiprq(x)) + E2(b)*(psipr(x)*phirq(x) - psir(x)*phiprq(x)))/(phir(x)*psipr(x) - phipr(x)*psir(x))
H = lambda b, x: (E3(b,x)**(-g2r/(g1r - g2r)))*((-E4(b,x))**(g1r/(g1r - g2r)))*(g1r - g2r)*(-g2r/g1r)**((g1r + g2r)/(g1r - g2r))

def get_b_star_lu(y):
	eq_H = lambda b : H(b,y) - 1
	start = (b_star_rq + y)/2
	b_star_l = fsolve(eq_H, start)[0]
	b_star_u = np.log(-((g2r**2)/(g1r**2))*E4(b_star_l, y)/E3(b_star_l, y))/(g1r - g2r)
	return b_star_l, b_star_u

#### Value function plus first and second derivative

def V(x, y):
	if (y <= y_l):
		b = b_star_y(y)
		if(x >= b):
			return (C3(b,y)*psir(b) + C4(b,y)*phir(b) + x - b , 1, 0)
		if(x < y):
			return (C1(b,y)*psirq(x) + C2(b,y)*phirq(x), C1(b,y)*psiprq(x) + C2(b,y)*phiprq(x), C1(b,y)*(g1rq**2)*psirq(x) + C2(b,y)*(g2rq**2)*phirq(x))
		else:
			return (C3(b,y)*psir(x) + C4(b,y)*phir(x), C3(b,y)*psipr(x) + C4(b,y)*phipr(x), C3(b,y)*(g1r**2)*psir(x) + C4(b,y)*(g2r**2)*phir(x))
	if(y >= y_u):
		if(x <= b_star_rq):
			return(Vrq(x), deltap(x)/deltap(b_star_rq), deltapp(x)/deltap(b_star_rq))
		else:
			return (Vrq(x), 1, 0)
	else:
		b_star_l, b_star_u = get_b_star_lu(y)
		if(x <= b_star_rq):
			return(Vrq(x), deltap(x)/deltap(b_star_rq), deltapp(x)/deltap(b_star_rq))
		if(b_star_rq < x and x < b_star_l):
			return (Vrq(x), 1, 0)
		if(b_star_l <= x and x < y):
			return(E1(b_star_l)*psirq(x) + E2(b_star_l)*phirq(x), E1(b_star_l)*psiprq(x) + E2(b_star_l)*phiprq(x), E1(b_star_l)*(g1rq**2)*psirq(x) + E2(b_star_l)*(g2rq**2)*phirq(x))
		if(y <= x and x < b_star_u):
			return(E3(b_star_l,y)*psir(x) + E4(b_star_l, y)*phir(x), E3(b_star_l, y)*psipr(x) + E4(b_star_l, y)*phipr(x), E3(b_star_l, y)*(g1r**2)*psir(x) + E4(b_star_l, y)*(g2r**2)*phir(x))
		if(b_star_u <= x):
			return(E3(b_star_l, y)*psir(b_star_u) + E4(b_star_l, y)*phir(b_star_u) + x - b_star_u, 1, 0)


#### Run code
print('')
print('Parameters set : ')
print('mu = ', mu)
print('sigma = ', sigma)
print('r = ', r)
print('q = ', q)
print('(y_l, y_u): ', y_l, y_u)


########### Set y
#y = (y_l + y_u)/2
#y = y_l*.9 + y_u*.1
#y = y_u*1.001
y = y_l*.9

print('y: ', y)
print('')

###### Make compatible to Latex layout
plt.rcParams['text.usetex'] = True



if(y < y_l):
	print('Case 1 (y small):')
	b_star = b_star_y(y)
	print('b_star(y): ', b_star)
	plt.axvline(x = b_star, color = 'green', label = r'$b^{*}(y)$', linestyle = '--')


if(y_l < y and y < y_u):
	print('Case 2 (y intermediate):')
	b_star_l, b_star_u = get_b_star_lu(y)
	print('b_star_rq, b_star_l, b_star_u: ', b_star_rq, get_b_star_lu(y))
	plt.axvline(x = b_star_l, color = 'green', label =r'$ \underline{b}^{*}(y)$', linestyle = '--')
	plt.axvline(x = b_star_u, color = 'green', label = r'$ \overline{b}^{*}(y)$', linestyle = '--')

if(y_u <= y):
	print('Case 3 (y large):')
	print('b_star_rq: ', b_star_rq)
	plt.axvline(x = b_star_rq, color = 'green', label = r'$b^{*}_{r+q}$', linestyle = '--')


##### Plots 

step_size = 0.001
X = np.arange(0,4.5, step_size)
#X2 = np.arange(y_l,y_u, step_size)
plt.plot(X, [V(x,y)[1] for x in X])
#plt.plot(X, [E3(b, y) for b in X])
#plt.plot(X, [get_b_star_lu(y)[0] for y in X], color = 'green')
#plt.plot(X, [get_b_star_lu(y)[1] for y in X], color = 'green')
#plt.axvline(x = b_star_rq, color = 'green', label = r'$b^{*}_{r+q}$', linestyle = '--')
#plt.axhline(y = 1, color = 'g', label = 'brq^*', linestyle = '--')
plt.axvline(x = y, color = 'red', label = r'$y$', linestyle = 'dotted')
#plt.axvline(x = y_l, color = 'purple', label = 'y_l', linestyle = '--')
#plt.axvline(x = y_u, color = 'purple', label = 'y_u', linestyle = '--')
plt.legend(loc = 'right', prop={'size': 15})
#plt.plot(X2, X2, color = 'red', linestyle = 'dotted')
plt.savefig("../Figures/test.pdf", bbox_inches="tight", transparent=True)
plt.show()







