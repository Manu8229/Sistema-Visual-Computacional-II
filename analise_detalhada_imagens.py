"""
Análise Detalhada de Imagens Aprovadas vs Reprovadas
======================================================
Compara características concretas das imagens de referência (aprovadas)
com as imagens que foram reprovadas para identificar diferenças específicas.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import json
from datetime import datetime

class AnalisadorImagens:
    """Analisa imagens aprovadas e reprovadas com métricas concretas"""
    
    def __init__(self):
        self.resultados = {
            'data_analise': datetime.now().isoformat(),
            'referencias': [],
            'reprovadas': [],
            'comparacao': {}
        }
    
    def analisar_imagem(self, caminho: Path) -> Dict:
        """Extrai métricas detalhadas de uma imagem"""
        img = cv2.imread(str(caminho), cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            return {'erro': 'Não foi possível carregar a imagem'}
        
        # Métricas básicas
        altura, largura = img.shape
        total_pixels = altura * largura
        
        # Estatísticas de intensidade
        media = np.mean(img)
        desvio_padrao = np.std(img)
        minimo = np.min(img)
        maximo = np.max(img)
        mediana = np.median(img)
        
        # Análise de histograma
        histograma = cv2.calcHist([img], [0], None, [256], [0, 256])
        histograma = histograma.flatten()
        
        # Análise de pixels por faixa de intensidade
        pixels_muito_escuros = np.sum(img < 30)  # < 30
        pixels_escuros = np.sum((img >= 30) & (img < 85))  # 30-85
        pixels_medios = np.sum((img >= 85) & (img < 170))  # 85-170
        pixels_claros = np.sum((img >= 170) & (img < 220))  # 170-220
        pixels_muito_claros = np.sum(img >= 220)  # >= 220
        
        # Porcentagens
        pct_muito_escuros = (pixels_muito_escuros / total_pixels) * 100
        pct_escuros = (pixels_escuros / total_pixels) * 100
        pct_medios = (pixels_medios / total_pixels) * 100
        pct_claros = (pixels_claros / total_pixels) * 100
        pct_muito_claros = (pixels_muito_claros / total_pixels) * 100
        
        # Análise de bordas (defeitos potenciais)
        bordas = cv2.Canny(img, 30, 100)
        pixels_borda = np.sum(bordas > 0)
        pct_bordas = (pixels_borda / total_pixels) * 100
        
        # Análise de gradiente (variações bruscas)
        grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        gradiente = np.sqrt(grad_x**2 + grad_y**2)
        gradiente_medio = np.mean(gradiente)
        gradiente_max = np.max(gradiente)
        
        # Análise de textura (Local Binary Pattern simplificado)
        # Variação local
        kernel = np.ones((3,3), np.float32) / 9
        img_suave = cv2.filter2D(img, -1, kernel)
        variacao_local = np.std(img - img_suave)
        
        # Detecção de arranhões (linhas horizontais e verticais)
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        arranhoes_h = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel_h, iterations=2)
        pixels_arranhao_h = np.sum(arranhoes_h > 50)
        
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        arranhoes_v = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel_v, iterations=2)
        pixels_arranhao_v = np.sum(arranhoes_v > 50)
        
        pct_arranhoes = ((pixels_arranhao_h + pixels_arranhao_v) / total_pixels) * 100
        
        # Detecção de poros (pequenas manchas circulares)
        kernel_poro = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        poros = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel_poro, iterations=2)
        pixels_poros = np.sum(poros > 50)
        pct_poros = (pixels_poros / total_pixels) * 100
        
        # Análise de sujeira (manchas escuras)
        _, sujeira = cv2.threshold(img, 30, 255, cv2.THRESH_BINARY_INV)
        kernel_noise = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        sujeira = cv2.morphologyEx(sujeira, cv2.MORPH_OPEN, kernel_noise, iterations=1)
        pixels_sujeira = np.sum(sujeira > 0)
        pct_sujeira = (pixels_sujeira / total_pixels) * 100
        
        # Análise de uniformidade (quanto mais uniforme, melhor)
        uniformidade = 1.0 / (1.0 + desvio_padrao)
        
        # Análise de contraste
        contraste = maximo - minimo
        
        # Entropia (complexidade da imagem)
        histograma_norm = histograma / np.sum(histograma)
        entropia = -np.sum(histograma_norm * np.log2(histograma_norm + 1e-10))
        
        return {
            'caminho': str(caminho),
            'nome': caminho.name,
            'dimensoes': {
                'largura': int(largura),
                'altura': int(altura),
                'total_pixels': int(total_pixels)
            },
            'intensidade': {
                'media': float(media),
                'desvio_padrao': float(desvio_padrao),
                'minimo': int(minimo),
                'maximo': int(maximo),
                'mediana': float(mediana),
                'contraste': int(contraste)
            },
            'distribuicao_pixels': {
                'muito_escuros_pct': float(pct_muito_escuros),
                'escuros_pct': float(pct_escuros),
                'medios_pct': float(pct_medios),
                'claros_pct': float(pct_claros),
                'muito_claros_pct': float(pct_muito_claros)
            },
            'defeitos_detectados': {
                'bordas_pct': float(pct_bordas),
                'arranhoes_pct': float(pct_arranhoes),
                'poros_pct': float(pct_poros),
                'sujeira_pct': float(pct_sujeira),
                'total_defeitos_pct': float(pct_bordas + pct_arranhoes + pct_poros + pct_sujeira)
            },
            'textura': {
                'variacao_local': float(variacao_local),
                'gradiente_medio': float(gradiente_medio),
                'gradiente_max': float(gradiente_max),
                'uniformidade': float(uniformidade),
                'entropia': float(entropia)
            }
        }
    
    def analisar_diretorio_referencias(self, diretorio: str):
        """Analisa todas as imagens de referência (aprovadas)"""
        print(f"\n{'='*80}")
        print(f"📁 Analisando Imagens de Referência: {diretorio}")
        print(f"{'='*80}")
        
        pasta = Path(diretorio)
        if not pasta.exists():
            print(f"❌ Diretório não encontrado: {diretorio}")
            return
        
        imagens = list(pasta.glob("*.png")) + list(pasta.glob("*.jpg"))
        
        if not imagens:
            print(f"⚠️ Nenhuma imagem encontrada em {diretorio}")
            return
        
        print(f"✅ Encontradas {len(imagens)} imagens de referência")
        
        for img_path in imagens:
            print(f"\n  Analisando: {img_path.name}...")
            resultado = self.analisar_imagem(img_path)
            self.resultados['referencias'].append(resultado)
    
    def analisar_imagens_reprovadas(self, diretorio: str):
        """Analisa imagens que foram reprovadas"""
        print(f"\n{'='*80}")
        print(f"❌ Analisando Imagens Reprovadas: {diretorio}")
        print(f"{'='*80}")
        
        pasta = Path(diretorio)
        if not pasta.exists():
            print(f"❌ Diretório não encontrado: {diretorio}")
            return
        
        imagens = list(pasta.glob("*.png")) + list(pasta.glob("*.jpg"))
        
        if not imagens:
            print(f"⚠️ Nenhuma imagem reprovada encontrada")
            return
        
        print(f"✅ Encontradas {len(imagens)} imagens reprovadas")
        
        for img_path in imagens:
            print(f"\n  Analisando: {img_path.name}...")
            resultado = self.analisar_imagem(img_path)
            self.resultados['reprovadas'].append(resultado)
    
    def calcular_medias_grupo(self, grupo: List[Dict]) -> Dict:
        """Calcula médias das métricas de um grupo de imagens"""
        if not grupo:
            return {}
        
        medias = {
            'intensidade_media': np.mean([img['intensidade']['media'] for img in grupo]),
            'desvio_padrao_medio': np.mean([img['intensidade']['desvio_padrao'] for img in grupo]),
            'contraste_medio': np.mean([img['intensidade']['contraste'] for img in grupo]),
            'muito_escuros_pct': np.mean([img['distribuicao_pixels']['muito_escuros_pct'] for img in grupo]),
            'escuros_pct': np.mean([img['distribuicao_pixels']['escuros_pct'] for img in grupo]),
            'medios_pct': np.mean([img['distribuicao_pixels']['medios_pct'] for img in grupo]),
            'claros_pct': np.mean([img['distribuicao_pixels']['claros_pct'] for img in grupo]),
            'muito_claros_pct': np.mean([img['distribuicao_pixels']['muito_claros_pct'] for img in grupo]),
            'bordas_pct': np.mean([img['defeitos_detectados']['bordas_pct'] for img in grupo]),
            'arranhoes_pct': np.mean([img['defeitos_detectados']['arranhoes_pct'] for img in grupo]),
            'poros_pct': np.mean([img['defeitos_detectados']['poros_pct'] for img in grupo]),
            'sujeira_pct': np.mean([img['defeitos_detectados']['sujeira_pct'] for img in grupo]),
            'total_defeitos_pct': np.mean([img['defeitos_detectados']['total_defeitos_pct'] for img in grupo]),
            'uniformidade': np.mean([img['textura']['uniformidade'] for img in grupo]),
            'gradiente_medio': np.mean([img['textura']['gradiente_medio'] for img in grupo]),
            'entropia': np.mean([img['textura']['entropia'] for img in grupo])
        }
        
        return medias
    
    def comparar_grupos(self):
        """Compara estatisticamente os grupos de imagens"""
        print(f"\n{'='*80}")
        print(f"📊 COMPARAÇÃO: Aprovadas vs Reprovadas")
        print(f"{'='*80}")
        
        if not self.resultados['referencias']:
            print("❌ Sem imagens de referência para comparar")
            return
        
        if not self.resultados['reprovadas']:
            print("❌ Sem imagens reprovadas para comparar")
            return
        
        medias_ref = self.calcular_medias_grupo(self.resultados['referencias'])
        medias_rep = self.calcular_medias_grupo(self.resultados['reprovadas'])
        
        self.resultados['comparacao'] = {
            'referencias': medias_ref,
            'reprovadas': medias_rep,
            'diferencas': {}
        }
        
        print(f"\n📈 MÉTRICAS MÉDIAS:")
        print(f"\n{'Métrica':<30} | {'Aprovadas':<15} | {'Reprovadas':<15} | {'Diferença':<15}")
        print(f"{'-'*80}")
        
        for metrica in medias_ref.keys():
            valor_ref = medias_ref[metrica]
            valor_rep = medias_rep[metrica]
            diferenca = valor_rep - valor_ref
            pct_diferenca = (diferenca / valor_ref * 100) if valor_ref != 0 else 0
            
            self.resultados['comparacao']['diferencas'][metrica] = {
                'absoluta': float(diferenca),
                'percentual': float(pct_diferenca)
            }
            
            # Formatar com cores (emoji) baseado na diferença
            if abs(pct_diferenca) > 50:
                emoji = "🔴"  # Diferença crítica
            elif abs(pct_diferenca) > 20:
                emoji = "🟡"  # Diferença significativa
            else:
                emoji = "🟢"  # Diferença aceitável
            
            print(f"{metrica:<30} | {valor_ref:>13.2f}  | {valor_rep:>13.2f}  | {emoji} {diferenca:>+10.2f} ({pct_diferenca:>+6.1f}%)")
    
    def identificar_motivos_reprova(self):
        """Identifica os principais motivos das reprovações"""
        print(f"\n{'='*80}")
        print(f"🔍 ANÁLISE DE MOTIVOS DE REPROVAÇÃO")
        print(f"{'='*80}")
        
        if not self.resultados['comparacao']:
            print("❌ Execute comparar_grupos() primeiro")
            return
        
        diferencas = self.resultados['comparacao']['diferencas']
        
        # Ordenar diferenças por magnitude (valor absoluto)
        diferencas_ordenadas = sorted(
            diferencas.items(),
            key=lambda x: abs(x[1]['percentual']),
            reverse=True
        )
        
        print(f"\n🎯 TOP 10 DIFERENÇAS MAIS SIGNIFICATIVAS:\n")
        
        motivos = []
        for i, (metrica, valores) in enumerate(diferencas_ordenadas[:10], 1):
            pct = valores['percentual']
            abs_val = valores['absoluta']
            
            if abs(pct) > 50:
                nivel = "CRÍTICO"
                emoji = "🔴"
            elif abs(pct) > 20:
                nivel = "ALTO"
                emoji = "🟡"
            else:
                nivel = "MODERADO"
                emoji = "🟢"
            
            print(f"{i:2d}. {emoji} {metrica:<30} | Diferença: {pct:>+7.1f}% ({abs_val:>+8.2f}) | Nível: {nivel}")
            
            motivos.append({
                'ranking': i,
                'metrica': metrica,
                'diferenca_percentual': float(pct),
                'diferenca_absoluta': float(abs_val),
                'nivel': nivel
            })
        
        self.resultados['motivos_reprova'] = motivos
        
        # Análise específica de defeitos
        print(f"\n{'='*80}")
        print(f"🔬 ANÁLISE DETALHADA DE DEFEITOS")
        print(f"{'='*80}\n")
        
        ref = self.resultados['comparacao']['referencias']
        rep = self.resultados['comparacao']['reprovadas']
        
        print(f"Defeitos em APROVADAS (média):")
        print(f"  • Bordas: {ref['bordas_pct']:.2f}%")
        print(f"  • Arranhões: {ref['arranhoes_pct']:.2f}%")
        print(f"  • Poros: {ref['poros_pct']:.2f}%")
        print(f"  • Sujeira: {ref['sujeira_pct']:.2f}%")
        print(f"  • TOTAL: {ref['total_defeitos_pct']:.2f}%")
        
        print(f"\nDefeitos em REPROVADAS (média):")
        print(f"  • Bordas: {rep['bordas_pct']:.2f}% ({rep['bordas_pct']-ref['bordas_pct']:+.2f}%)")
        print(f"  • Arranhões: {rep['arranhoes_pct']:.2f}% ({rep['arranhoes_pct']-ref['arranhoes_pct']:+.2f}%)")
        print(f"  • Poros: {rep['poros_pct']:.2f}% ({rep['poros_pct']-ref['poros_pct']:+.2f}%)")
        print(f"  • Sujeira: {rep['sujeira_pct']:.2f}% ({rep['sujeira_pct']-ref['sujeira_pct']:+.2f}%)")
        print(f"  • TOTAL: {rep['total_defeitos_pct']:.2f}% ({rep['total_defeitos_pct']-ref['total_defeitos_pct']:+.2f}%)")
        
        # Conclusões
        print(f"\n{'='*80}")
        print(f"💡 CONCLUSÕES E RECOMENDAÇÕES")
        print(f"{'='*80}\n")
        
        conclusoes = []
        
        # Análise de defeitos totais
        diff_defeitos = rep['total_defeitos_pct'] - ref['total_defeitos_pct']
        if diff_defeitos > 2.0:
            conclusoes.append({
                'tipo': 'CRÍTICO',
                'mensagem': f"Imagens reprovadas têm {diff_defeitos:.2f}% a mais de defeitos detectados"
            })
        
        # Análise de intensidade
        diff_intensidade = abs(rep['intensidade_media'] - ref['intensidade_media'])
        if diff_intensidade > 20:
            conclusoes.append({
                'tipo': 'ALTO',
                'mensagem': f"Grande diferença de iluminação/exposição: {diff_intensidade:.1f} unidades"
            })
        
        # Análise de uniformidade
        diff_uniformidade = ref['uniformidade'] - rep['uniformidade']
        if diff_uniformidade > 0.02:
            conclusoes.append({
                'tipo': 'ALTO',
                'mensagem': f"Imagens reprovadas são {diff_uniformidade:.3f} menos uniformes"
            })
        
        # Análise de arranhões
        diff_arranhoes = rep['arranhoes_pct'] - ref['arranhoes_pct']
        if diff_arranhoes > 1.0:
            conclusoes.append({
                'tipo': 'CRÍTICO',
                'mensagem': f"Arranhões {diff_arranhoes:.2f}% acima do padrão aprovado"
            })
        
        # Análise de sujeira
        diff_sujeira = rep['sujeira_pct'] - ref['sujeira_pct']
        if diff_sujeira > 0.5:
            conclusoes.append({
                'tipo': 'ALTO',
                'mensagem': f"Sujeira {diff_sujeira:.2f}% acima do padrão aprovado"
            })
        
        for i, conclusao in enumerate(conclusoes, 1):
            emoji = "🔴" if conclusao['tipo'] == "CRÍTICO" else "🟡"
            print(f"{i}. {emoji} [{conclusao['tipo']}] {conclusao['mensagem']}")
        
        self.resultados['conclusoes'] = conclusoes
    
    def salvar_relatorio(self, arquivo: str = "relatorio_analise_imagens.json"):
        """Salva relatório completo em JSON"""
        caminho = Path(arquivo)
        with open(caminho, 'w', encoding='utf-8') as f:
            json.dump(self.resultados, f, indent=2, ensure_ascii=False)
        print(f"\n✅ Relatório salvo em: {caminho.absolute()}")
    
    def gerar_relatorio_visual(self):
        """Gera relatório visual com matplotlib (se disponível)"""
        try:
            import matplotlib.pyplot as plt
            
            if not self.resultados['referencias'] or not self.resultados['reprovadas']:
                print("⚠️ Dados insuficientes para gerar gráfico")
                return
            
            # Preparar dados
            metricas = ['bordas_pct', 'arranhoes_pct', 'poros_pct', 'sujeira_pct']
            labels = ['Bordas', 'Arranhões', 'Poros', 'Sujeira']
            
            ref_valores = [
                self.resultados['comparacao']['referencias'][m]
                for m in metricas
            ]
            
            rep_valores = [
                self.resultados['comparacao']['reprovadas'][m]
                for m in metricas
            ]
            
            # Criar gráfico
            x = np.arange(len(labels))
            width = 0.35
            
            fig, ax = plt.subplots(figsize=(12, 6))
            bars1 = ax.bar(x - width/2, ref_valores, width, label='Aprovadas', color='green', alpha=0.7)
            bars2 = ax.bar(x + width/2, rep_valores, width, label='Reprovadas', color='red', alpha=0.7)
            
            ax.set_xlabel('Tipo de Defeito', fontsize=12)
            ax.set_ylabel('Porcentagem (%)', fontsize=12)
            ax.set_title('Comparação de Defeitos: Aprovadas vs Reprovadas', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
            
            # Adicionar valores nas barras
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.2f}%',
                           ha='center', va='bottom', fontsize=9)
            
            plt.tight_layout()
            plt.savefig('comparacao_defeitos.png', dpi=300, bbox_inches='tight')
            print("\n📊 Gráfico salvo em: comparacao_defeitos.png")
            plt.show()
            
        except ImportError:
            print("\n⚠️ Matplotlib não disponível - pulando gráfico visual")


def main():
    """Executa análise completa"""
    print("\n" + "="*80)
    print("🔬 ANÁLISE DETALHADA DE IMAGENS - Sistema de Inspeção")
    print("="*80)
    
    analisador = AnalisadorImagens()
    
    # Diretórios a analisar
    dir_ref_std = r"c:\Users\dw\Desktop\Sistema Visual computacional\Imagens Gradienty Aprovadas std"
    dir_ref_tst = r"c:\Users\dw\Desktop\Sistema Visual computacional\Imagens Gradienty Aprovadas tst"
    dir_reprovadas = r"c:\Users\dw\Desktop\Sistema Visual computacional\Resultados_Inspecao\raw"
    
    # Analisar referências
    analisador.analisar_diretorio_referencias(dir_ref_std)
    analisador.analisar_diretorio_referencias(dir_ref_tst)
    
    # Analisar reprovadas
    analisador.analisar_imagens_reprovadas(dir_reprovadas)
    
    # Comparar e identificar motivos
    analisador.comparar_grupos()
    analisador.identificar_motivos_reprova()
    
    # Salvar relatório
    analisador.salvar_relatorio("relatorio_analise_detalhada.json")
    
    # Gerar gráfico visual
    analisador.gerar_relatorio_visual()
    
    print("\n" + "="*80)
    print("✅ Análise concluída com sucesso!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
