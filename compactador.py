"""Compactador/descompactador de imagens BMP com meu formato proprio(.ray).

    python compactador.py c benchmark.bmp benchmark_compac.ray 10    -> compacta
    python compactador.py d benchmark_compac.ray benchmark_rec.bmp   -> descompacta

Se o passo nao for informado, usa 10.

Compactação:  BMP -> DPCM com quantização: Preve o pixel pelo vizinho, guarda o erro e arredonda de acordo com o passo(COM perdas)
                  -> Huffman: Valores frequentes ganham códigos curtos(SEM perdas)
"""
import heapq
import os
import struct
import sys
from collections import Counter
from math import log10

ASSINATURA = b"RY"
CABECALHO = "<2sHHB"
PASSO_PADRAO = 10


#LEITURA E GRAVAÇÃO DE BMP
#img[y][x] = (R, G, B), com y = 0 sendo a linha DE CIMA

def ler_bmp(caminho):
    with open(caminho, "rb") as f:
        dados = f.read()

    if dados[0:2] != b"BM":
        raise ValueError("Não é um arquivo BMP")

    offset_pixels = struct.unpack_from("<I", dados, 10)[0]
    largura, altura = struct.unpack_from("<ii", dados, 18)
    bits = struct.unpack_from("<H", dados, 28)[0]
    compressao = struct.unpack_from("<I", dados, 30)[0]

    if bits != 24 or compressao != 0:
        raise ValueError(f"Só BMP 24 bits sem compressão (veio {bits} bits)")

    de_baixo_pra_cima = altura > 0   #normalmente o BMP guarda a última linha primeiro
    altura = abs(altura)

    #cada linha é preenchida (padding) até múltiplo de 4 bytes
    tam_linha = (largura * 3 + 3) // 4 * 4

    img = []
    for y in range(altura):
        ini = offset_pixels + y * tam_linha
        linha = []
        for x in range(largura):
            b, g, r = dados[ini + x * 3: ini + x * 3 + 3]  #BMP guarda em BGR
            linha.append((r, g, b))
        img.append(linha)

    if de_baixo_pra_cima:
        img.reverse()
    return img

def gravar_bmp(caminho, img):
    altura = len(img)
    largura = len(img[0])
    tam_linha = (largura * 3 + 3) // 4 * 4
    padding = bytes(tam_linha - largura * 3)
    tam_pixels = tam_linha * altura
    offset = 54

    cab = b"BM" + struct.pack("<IHHI", offset + tam_pixels, 0, 0, offset)
    cab += struct.pack("<IiiHHIIiiII", 40, largura, altura, 1, 24, 0,
                       tam_pixels, 2835, 2835, 0, 0)

    corpo = bytearray()
    for linha in reversed(img):          #grava de baixo pra cima
        for (r, g, b) in linha:
            corpo += bytes((b, g, r))
        corpo += padding

    with open(caminho, "wb") as f:
        f.write(cab + corpo)

#DPCM COM PERDAS
#Cada canal (R, G, B) é tratado separadamente.

def _clamp(v):
    return 0 if v < 0 else 255 if v > 255 else v

def dpcm_codificar(img, passo):
    """Retorna [simbolos_R, simbolos_G, simbolos_B]."""
    altura, largura = len(img), len(img[0])
    canais = []
    for c in range(3):
        simbolos = []
        for y in range(altura):
            pred = 128
            for x in range(largura):
                pixel = img[y][x][c]
                erro = pixel - pred
                #divisão com piso: arredonda para o inteiro mais próximo,
                #inclusive para erros negativos (passo=1 não perde nada)
                q = (erro + passo // 2) // passo
                simbolos.append(q)
                pred = _clamp(pred + q * passo)
        canais.append(simbolos)
    return canais

def dpcm_decodificar(canais, largura, altura, passo):
    """Inverso: recebe [simbolos_R, simbolos_G, simbolos_B], devolve img."""
    img = [[[0, 0, 0] for _ in range(largura)] for _ in range(altura)]
    for c in range(3):
        i = 0
        for y in range(altura):
            pred = 128
            for x in range(largura):
                pred = _clamp(pred + canais[c][i] * passo)
                img[y][x][c] = pred
                i += 1
    return [[tuple(p) for p in linha] for linha in img]

#HUFFMAN CANÔNICO (sem perdas)

def _comprimentos(freq):
    """freq: {simbolo: frequencia}. Retorna {simbolo: comprimento_do_codigo}."""
    if len(freq) == 1:                       #caso especial: um símbolo só
        return {s: 1 for s in freq}

    #cada item do heap: (frequencia, desempate, {simbolo: profundidade})
    heap = [(f, i, {s: 0}) for i, (s, f) in enumerate(sorted(freq.items()))]
    heapq.heapify(heap)
    contador = len(heap)
    while len(heap) > 1:
        f1, _, a = heapq.heappop(heap)
        f2, _, b = heapq.heappop(heap)
        #juntar dois nós = todo símbolo desce um nível
        fundido = {s: d + 1 for s, d in a.items()}
        fundido.update({s: d + 1 for s, d in b.items()})
        heapq.heappush(heap, (f1 + f2, contador, fundido))
        contador += 1
    return heap[0][2]

def _codigos_canonicos(comprimentos):
    """{simbolo: comprimento} -> {simbolo: (codigo_inteiro, comprimento)}."""
    codigos = {}
    codigo = 0
    ant = 0
    for s, comp in sorted(comprimentos.items(), key=lambda t: (t[1], t[0])):
        codigo <<= (comp - ant)              #ao aumentar o tamanho, desloca
        codigos[s] = (codigo, comp)
        codigo += 1
        ant = comp
    return codigos

def huffman_codificar(simbolos):
    n = len(simbolos)
    if n == 0:
        return struct.pack("<hHII", 0, 0, 0, 0)

    freq = Counter(simbolos)
    comps = _comprimentos(freq)
    codigos = _codigos_canonicos(comps)

    menor, maior = min(freq), max(freq)
    faixa = maior - menor + 1
    tabela = bytes(comps.get(menor + i, 0) for i in range(faixa))  

    #empacota os bits usando um acumulador inteiro
    saida = bytearray()
    acc = 0
    nbits = 0
    for s in simbolos:
        cod, comp = codigos[s]
        acc = (acc << comp) | cod
        nbits += comp
        while nbits >= 8:
            nbits -= 8
            saida.append((acc >> nbits) & 0xFF)
        acc &= (1 << nbits) - 1              #descarta bits já gravados
    if nbits:                                #último byte, completa com zeros
        saida.append((acc << (8 - nbits)) & 0xFF)

    cab = struct.pack("<hHII", menor, faixa, n, len(saida))
    return cab + tabela + bytes(saida)

def huffman_decodificar(dados, pos=0):
    """Retorna (lista_de_simbolos, posicao_depois_do_bloco)."""
    menor, faixa, n, tam_bits = struct.unpack_from("<hHII", dados, pos)
    pos += struct.calcsize("<hHII")
    if n == 0:
        return [], pos

    comps = {}
    for i in range(faixa):
        c = dados[pos + i]
        if c:
            comps[menor + i] = c
    pos += faixa
    codigos = _codigos_canonicos(comps)

    #dicionário (comprimento, codigo) -> simbolo
    inverso = {(comp, cod): s for s, (cod, comp) in codigos.items()}
    comp_max = max(comps.values())

    simbolos = []
    cod = 0
    comp = 0
    for byte in dados[pos:pos + tam_bits]:
        for k in range(7, -1, -1):
            cod = (cod << 1) | ((byte >> k) & 1)
            comp += 1
            s = inverso.get((comp, cod))
            if s is not None:
                simbolos.append(s)
                if len(simbolos) == n:
                    return simbolos, pos + tam_bits
                cod = 0
                comp = 0
            elif comp > comp_max:
                raise ValueError("Dados corrompidos")
    return simbolos, pos + tam_bits


#COMPACTAR / DESCOMPACTAR (formato .ray)

def compactar(entrada, saida, passo=PASSO_PADRAO):
    img = ler_bmp(entrada)
    altura, largura = len(img), len(img[0])

    canais = dpcm_codificar(img, passo)          #técnica 1 (com perdas)

    dados = struct.pack(CABECALHO, ASSINATURA, largura, altura, passo)
    for simbolos in canais:
        dados += huffman_codificar(simbolos)     #técnica 2 (sem perdas)

    with open(saida, "wb") as f:
        f.write(dados)

    original = os.path.getsize(entrada)
    novo = len(dados)
    print(f"{largura}x{altura}, passo {passo}")
    print(f"original: {original} bytes | compactado: {novo} bytes")
    print(f"taxa de compressão: {original / novo:.2f}:1")

def descompactar(entrada, saida):
    with open(entrada, "rb") as f:
        dados = f.read()

    assinatura, largura, altura, passo = struct.unpack_from(CABECALHO, dados, 0)
    if assinatura != ASSINATURA:
        raise ValueError("Arquivo não está no formato .ray esperado")
    pos = struct.calcsize(CABECALHO)

    canais = []
    for _ in range(3):
        simbolos, pos = huffman_decodificar(dados, pos)
        canais.append(simbolos)

    img = dpcm_decodificar(canais, largura, altura, passo)
    gravar_bmp(saida, img)
    print(f"descompactado: {largura}x{altura} -> {saida}")

#AVALIAÇÃO: taxa de compressão e perdas

FATOR_DIF = 20


def avaliar(caminho, passo):
    base = os.path.splitext(caminho)[0]
    ray = f"{base}_p{passo}.ray"
    rec = f"{base}_p{passo}_rec.bmp"
    dif = f"{base}_p{passo}_dif.bmp"

    compactar(caminho, ray, passo)
    descompactar(ray, rec)

    orig = ler_bmp(caminho)
    nova = ler_bmp(rec)
    h, w = len(orig), len(orig[0])

    soma_quad = 0
    erro_max = 0
    alterados = 0
    imagem_dif = []
    for y in range(h):
        linha = []
        for x in range(w):
            difs = [abs(orig[y][x][c] - nova[y][x][c]) for c in range(3)]
            soma_quad += sum(d * d for d in difs)
            erro_max = max(erro_max, max(difs))
            if any(difs):
                alterados += 1
            linha.append(tuple(min(255, d * FATOR_DIF) for d in difs))
        imagem_dif.append(linha)
    gravar_bmp(dif, imagem_dif)

    mse = soma_quad / (w * h * 3)
    psnr = float("inf") if mse == 0 else 10 * log10(255 ** 2 / mse)

    tam_orig = os.path.getsize(caminho)
    tam_ray = os.path.getsize(ray)
    print("-" * 50)
    print(f"passo {passo}")
    print(f"  taxa de compressão : {tam_orig / tam_ray:.2f}:1")
    print(f"  redução de tamanho : {100 * (1 - tam_ray / tam_orig):.1f}%")
    print(f"  PSNR               : {psnr:.1f} dB")
    print(f"  erro máximo/pixel  : {erro_max} (de 255)")
    print(f"  pixels alterados   : {100 * alterados / (w * h):.1f}%")
    print("-" * 50)
#---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "c":
        passo = int(sys.argv[4]) if len(sys.argv) > 4 else PASSO_PADRAO
        compactar(sys.argv[2], sys.argv[3], passo)
    elif len(sys.argv) >= 4 and sys.argv[1] == "d":
        descompactar(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 3 and sys.argv[1] == "a":
        passos = [int(p) for p in sys.argv[3:]] or [PASSO_PADRAO]
        for p in passos:
            avaliar(sys.argv[2], p)
    else:
        print(__doc__)
