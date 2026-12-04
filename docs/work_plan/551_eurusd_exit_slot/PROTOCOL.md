# 551. Contraste previo: salida versus disponibilidad de la cuenta

Repetir los cuatro años, pronósticos y política de 550, con el perfil completo,
sin ajustar parámetros. Capital inicial: USD 10.000 por año y por cuenta.

1. Reproducir el libro de 550. En cada fill observado comparar el neto de la
   salida efectiva contra mantener las mismas unidades y barreras hasta
   SL/TP/calendario. Respetar gaps, prioridad del SL intrabar, spread,
   deslizamiento, comisión y financiación. Los pares pueden solaparse:
   su suma describe decisiones, no una cuenta operable.
2. H: cuenta sin salida discrecional. B: mismas entradas que H, con salida
   temprana y embargo de la ranura hasta que H pueda reabrir. A: cuenta
   original sin embargo. B-H mide el cierre sin reutilización; A-B el efecto
   incremental de reutilizar (incluye secuencia, operaciones desplazadas y
   capitalización). A-H debe coincidir con la suma de ambos.
3. Publicar resultados anuales, lado, destino de la posición mantenida,
   órdenes beneficiadas y perjudicadas; sin promover ni seleccionar parámetros.
