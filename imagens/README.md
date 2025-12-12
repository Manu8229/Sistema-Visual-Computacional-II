# Guia de Organização das Imagens

## Estrutura de Diretórios

```
imagens/
├── normal/     ← Coloque aqui as imagens da câmera NORMAL
└── shape/      ← Coloque aqui as imagens da câmera SHAPE (mesma nomenclatura)
```

## Regras de Nomenclatura

### ✅ IMPORTANTE: As imagens devem ter a MESMA nomenclatura nos dois diretórios!

**Exemplo correto:**
```
imagens/normal/peca_001.jpg
imagens/shape/peca_001.jpg

imagens/normal/20241109_143022.png  
imagens/shape/20241109_143022.png
```

### ❌ Exemplo incorreto:
```
imagens/normal/img1.jpg
imagens/shape/imagem1.jpg  ← Nome diferente!
```

## Formatos Suportados
- ✅ .jpg / .jpeg
- ✅ .png
- ✅ .bmp
- ✅ .tiff

## Como o Sistema Funciona

1. **Carregamento:** O sistema procura pares de imagens com o mesmo nome
2. **Comparação:** Compara a imagem SHAPE com a NORMAL
3. **Análise:** Detecta diferenças e defeitos
4. **Resultado:** 
   - ✅ **Aprovada** - Se não há defeitos significativos
   - ❌ **Reprovada** - Se encontrar defeitos (salva em `Resultados_Inspecao/`)

## Logs
- Todas as inspeções são salvas em `log_inspecoes.csv`
- Histórico completo no banco SQLite `historico_inspecao.db`