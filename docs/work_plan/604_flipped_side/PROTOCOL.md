# 604. Invertir la dirección sin cambiar el reloj

Se mantienen los 85 pares sellados en 603 (2020–2023), sus dos miembros,
la cuenta inicial plana de 10.000 USD, costes, reglas de riesgo y las dos
continuaciones nativas. Única intervención: invertir BUY/SELL inicial tanto
en el caso como en su control. No entrenar ni seleccionar otros pares.

Para un tick y una continuación, U = saldo terminal al abrir menos saldo
terminal al esperar. Por par, D = U(caso) − U(control). El contraste primario
es D(original) − D(invertida), promediado por continuación sobre todos los
pares, sin reemplazar rechazos. Comprobar que esperar da el mismo saldo en
ambas corridas. Desglosar por año y lado original, cuenta de fills, efecto
directo y posterior. Separar también U(original) − U(invertida) en casos y
controles: una diferencia de diferencias positiva por sí sola no significa
que el lado elegido fuese mejor en los propios casos. Diagnóstico TRAIN,
no promoción ni retorno de una cartera.
