# Imagens SHAPE

Coloque aqui as imagens capturadas pela câmera SHAPE (para inspeção de defeitos).

**IMPORTANTE:** Use exatamente o mesmo nome do arquivo correspondente na pasta `../normal/`

## Exemplos de nomes válidos:
- peca_001.jpg
- 20241109_143022.png
- produto_A_001.bmp
- lote_123_item_456.tiff

## ⚠️ Lembre-se:
- Cada imagem aqui deve ter uma correspondente em `../normal/`
- Os nomes devem ser IDÊNTICOS
- Formatos suportados: .jpg, .jpeg, .png, .bmp, .tiff

## Como funciona a inspeção:
1. O sistema compara esta imagem SHAPE com a NORMAL correspondente
2. Detecta diferenças e possíveis defeitos
3. Gera resultado: Aprovada ✅ ou Reprovada ❌
4. Se reprovada, salva imagem destacada em `../../Resultados_Inspecao/`