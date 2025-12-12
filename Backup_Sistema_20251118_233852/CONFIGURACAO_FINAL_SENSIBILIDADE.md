# ✅ CONFIGURAÇÃO FINAL - SENSIBILIDADE CALIBRADA

## 🎯 CALIBRAÇÃO REALIZADA

**Método**: Cross-validation com **70 imagens aprovadas**
- Cada imagem comparada com TODAS as outras (exceto ela mesma)
- Total: 4.900 comparações (70 x 70 - 70)
- Margem de bordas: 50 pixels

## 📊 RESULTADOS DA ANÁLISE

### Estatísticas das Imagens Aprovadas:
- **Mínima diferença**: 0.15%
- **Média**: 2.15%
- **Mediana**: 2.45%
- **90º Percentil**: 3.54%
- **95º Percentil**: 3.66%
- **Máxima diferença**: 4.07%

### Distribuição:
```
0-1%     [20 imagens] ████████████████████████████████████████
1-2%     [11 imagens] ██████████████████████
2-3%     [16 imagens] ████████████████████████████████
3-4%     [22 imagens] ████████████████████████████████████████████
4-5%     [ 1 imagem ] ██
```

## 🎯 SENSIBILIDADE RECOMENDADA: **3.66%**

### Por que 3.66%?
✅ **Aprova 95% das imagens que já foram aprovadas**
✅ **Reprova apenas 5% mais distantes** (possíveis outliers ou variações extremas)
✅ **Baseado em dados reais** da sua produção

### Taxas de Aprovação por Sensibilidade:
| Sensibilidade | Aprovadas | Taxa    | Status              |
|---------------|-----------|---------|---------------------|
| 3.00%         | 47/70     | 67.1%   | ⚠️ MUITO RIGOROSO   |
| **3.66%**     | **66/70** | **95%** | **✅ RECOMENDADO**  |
| 3.94%         | 69/70     | 98.6%   | ✅ Muito tolerante  |
| 4.50%+        | 70/70     | 100%    | ⚠️ Excessivo        |

## 💡 INTERPRETAÇÃO

### Variações NORMAIS (esperadas):
- **0% - 3.5%**: 90% das imagens aprovadas
- Causas: iluminação, posicionamento, pequenas variações de produção

### Variações SIGNIFICATIVAS:
- **3.7% - 4.1%**: 10% das imagens aprovadas (outliers)
- Ainda aprovadas, mas com maior variação

### Possíveis DEFEITOS:
- **> 4.5%**: Valores acima deste limite podem indicar defeitos reais

## 🔧 COMO USAR

### No Sistema:
1. **Sensibilidade padrão já configurada**: 3.66%
2. **Ajuste manual**: Use o slider se necessário
   - **Aumentar (3.7% - 4.0%)**: Mais tolerante, aprova mais
   - **Diminuir (3.0% - 3.5%)**: Mais rigoroso, reprova mais

### Monitoramento:
- Imagens **aprovadas** com diferença **< 3.66%**: ✅ Normal
- Imagens **reprovadas** com diferença **> 3.66%**: ❌ Verificar manualmente
- Se muitas reprovações: **Aumentar sensibilidade**
- Se muitos falsos positivos: **Diminuir sensibilidade**

## 📈 EXEMPLOS REAIS

### Imagens com MENOR variação (muito similares):
1. 0.15% - 251030_005819_0000000006 ↔ 251030_005852_0000000008
2. 0.25% - 251030_005927_0000000018 ↔ 251030_005935_0000000020
3. 0.26% - 251105_094041_0000000004 ↔ 251105_094058_0000000006

### Imagens com MAIOR variação (ainda aprovadas):
1. 4.07% - 251105_094616_0000000002 ↔ 251105_094721_0000000002
2. 3.97% - 251105_094538_0000000001 ↔ 251105_094611_0000000001
3. 3.88% - 251105_094543_0000000002 ↔ 251104_233743_0000000002

> ⚠️ **Nota**: A imagem com 4.07% está no limite. Com sensibilidade de 3.66%, 
> ela seria reprovada. Verifique se é realmente aceitável.

## ✅ SISTEMA ATUALIZADO

**Arquivo**: `imagens/normal/sistema_inspecao.py`
**Linha**: `carregar_sensibilidade()`
**Valor padrão**: `3.66%`

### Próximos Passos:
1. ✅ Execute o sistema: `python imagens/normal/sistema_inspecao.py`
2. ✅ Verifique se as imagens aprovadas são aceitas
3. ✅ Monitore por alguns dias
4. ⚙️ Ajuste fino conforme necessário (slider na interface)

## 📊 RELATÓRIO COMPLETO

Ver arquivo: `relatorio_calibracao.txt` (contém todas as 70 imagens ordenadas)

---
**Data da calibração**: 10/11/2025
**Dataset**: 70 imagens aprovadas
**Método**: Cross-validation
