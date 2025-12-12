"""
Teste de Correção de Falsos Positivos/Negativos
==============================================
Script para validar melhorias no sistema de detecção
"""

import sys
import numpy as np
import cv2
from pathlib import Path

# Adicionar diretório atual
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

try:
    from adaptive_quality import AdaptiveQualityChecker
    print("✅ Sistema adaptativo carregado")
except ImportError as e:
    print(f"❌ Erro ao carregar sistema adaptativo: {e}")
    sys.exit(1)

class QualityTester:
    """Testador de qualidade para validação de melhorias"""
    
    def __init__(self):
        self.checker = AdaptiveQualityChecker(sensitivity=8.0)
        self.test_cases = [
            # (SSIM, Defect%, Expected, Description)
            (0.95, 1.5, True, "Peça perfeita"),
            (0.92, 3.0, True, "Peça boa com pequenos defeitos"),
            (0.88, 5.5, True, "Peça aceitável no limite"),
            (0.85, 7.8, True, "Peça limítrofe - deve aprovar"),
            (0.82, 9.2, False, "Peça com defeitos moderados"),
            (0.78, 12.5, False, "Peça com muitos defeitos"),
            (0.70, 15.0, False, "Peça claramente defeituosa"),
            (0.65, 20.0, False, "Peça muito ruim"),
            
            # Casos problemáticos (histórico de falsos positivos/negativos)
            (0.89, 8.1, True, "Caso limítrofe - boa similaridade"),
            (0.81, 7.9, True, "Caso limítrofe - poucos defeitos"),
            (0.75, 6.0, False, "Baixa similaridade, poucos defeitos"),
            (0.90, 11.0, False, "Alta similaridade, muitos defeitos"),
        ]
        
    def run_validation(self):
        """Executa testes de validação"""
        print("="*60)
        print("🧪 TESTE DE CORREÇÃO DE FALSOS POSITIVOS/NEGATIVOS")
        print("="*60)
        
        correct_decisions = 0
        total_tests = len(self.test_cases)
        
        for i, (ssim, defect_pct, expected, description) in enumerate(self.test_cases, 1):
            print(f"\n[Teste {i}/{total_tests}] {description}")
            print(f"Entrada: SSIM={ssim:.3f}, Defeitos={defect_pct:.1f}%")
            
            # Testar sistema adaptativo
            approved, quality_score, details = self.checker.check_quality(
                ssim, defect_pct, None
            )
            
            # Verificar resultado
            correct = (approved == expected)
            if correct:
                correct_decisions += 1
                status = "✅ CORRETO"
            else:
                status = "❌ ERRO"
            
            expected_str = "APROVAR" if expected else "REJEITAR"
            result_str = "APROVADA" if approved else "REJEITADA"
            
            print(f"Esperado: {expected_str} | Resultado: {result_str} | {status}")
            print(f"Quality Score: {quality_score:.1f} | Detalhes: {details}")
            
            # Se erro, simular correção manual
            if not correct:
                print(f"🔧 Registrando correção manual...")
                self.checker.manual_correction(
                    ssim, defect_pct, quality_score, approved, expected
                )
        
        # Resultado final
        accuracy = correct_decisions / total_tests
        print("\n" + "="*60)
        print(f"📊 RESULTADO FINAL")
        print("="*60)
        print(f"Acertos: {correct_decisions}/{total_tests}")
        print(f"Precisão: {accuracy:.1%}")
        
        if accuracy >= 0.90:
            print("🎉 EXCELENTE: Sistema funcionando corretamente!")
        elif accuracy >= 0.80:
            print("✅ BOM: Algumas melhorias aplicadas")
        else:
            print("⚠️ NECESSITA MELHORIAS: Muitos erros detectados")
        
        # Análise detalhada
        print(f"\n📈 Análise de Performance:")
        performance = self.checker.calibrator.analyze_performance()
        for key, value in performance.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.3f}")
            elif key != 'thresholds':
                print(f"  {key}: {value}")
        
        print(f"\n🎛️ Thresholds Adaptativos:")
        for key, value in performance['thresholds'].items():
            print(f"  {key}: {value:.3f}")
        
        return accuracy
    
    def test_edge_cases(self):
        """Testa casos extremos e situações problemáticas"""
        print("\n" + "="*60)
        print("🔬 TESTE DE CASOS EXTREMOS")
        print("="*60)
        
        edge_cases = [
            (0.99, 0.1, True, "Peça quase perfeita"),
            (0.50, 25.0, False, "Peça muito defeituosa"),
            (0.80, 8.0, True, "Exatamente no limiar"),
            (0.79, 8.1, False, "Ligeiramente fora do limiar"),
            (1.00, 0.0, True, "Valores ideais teóricos"),
            (0.40, 30.0, False, "Valores extremos ruins"),
        ]
        
        for ssim, defect_pct, expected, description in edge_cases:
            print(f"\n{description}:")
            approved, score, details = self.checker.check_quality(ssim, defect_pct)
            result = "APROVADA" if approved else "REJEITADA"
            expected_str = "APROVAR" if expected else "REJEITAR"
            correct = "✅" if (approved == expected) else "❌"
            
            print(f"  SSIM: {ssim:.3f} | Defeitos: {defect_pct:.1f}%")
            print(f"  Esperado: {expected_str} | Resultado: {result} {correct}")
            print(f"  Score: {score:.1f} | {details}")

def run_comprehensive_test():
    """Executa teste completo do sistema"""
    
    print("🚀 Iniciando testes do sistema de correção...")
    
    tester = QualityTester()
    
    # Teste principal
    accuracy = tester.run_validation()
    
    # Teste de casos extremos
    tester.test_edge_cases()
    
    # Simulação de uso real
    print("\n" + "="*60)
    print("📊 SIMULAÇÃO DE USO REAL")
    print("="*60)
    
    # Simular sequência de imagens realistas
    realistic_sequence = [
        (0.91, 2.8, True, "Peça normal boa"),
        (0.87, 4.2, True, "Peça normal aceitável"), 
        (0.83, 6.8, True, "Peça no limite"),
        (0.79, 9.1, False, "Peça com defeitos"),
        (0.88, 3.5, True, "Outra peça boa"),
        (0.76, 11.8, False, "Peça rejeitada"),
        (0.90, 2.1, True, "Peça excelente"),
        (0.74, 13.2, False, "Peça com muitos defeitos"),
    ]
    
    correct_real = 0
    for i, (ssim, defect, expected, desc) in enumerate(realistic_sequence, 1):
        approved, score, _ = tester.checker.check_quality(ssim, defect)
        correct = (approved == expected)
        if correct:
            correct_real += 1
            
        status = "✅" if correct else "❌"
        result = "APROVADA" if approved else "REJEITADA"
        print(f"[{i}] {desc}: {result} (Score: {score:.1f}) {status}")
    
    real_accuracy = correct_real / len(realistic_sequence)
    print(f"\nPrecisão em uso real: {real_accuracy:.1%}")
    
    # Conclusão
    print("\n" + "="*60)
    print("🎯 CONCLUSÃO GERAL")
    print("="*60)
    
    overall_score = (accuracy + real_accuracy) / 2
    
    if overall_score >= 0.95:
        print("🏆 EXCELENTE: Sistema otimizado com alta precisão!")
        print("✅ Falsos positivos e negativos minimizados")
        print("✅ Thresholds adaptativos funcionando bem")
    elif overall_score >= 0.85:
        print("👍 BOM: Melhorias significativas aplicadas")
        print("✅ Maioria dos casos funciona corretamente")
        print("🔧 Pequenos ajustes podem ser necessários")
    else:
        print("⚠️ NECESSITA ATENÇÃO: Ainda há problemas")
        print("🔧 Sistema precisa de mais calibração")
        print("📊 Coletar mais dados reais para melhorias")
    
    print(f"\nScore geral: {overall_score:.1%}")
    
    return overall_score

if __name__ == "__main__":
    try:
        final_score = run_comprehensive_test()
        print(f"\n🎯 Teste concluído com score: {final_score:.1%}")
        
    except Exception as e:
        print(f"❌ Erro durante o teste: {e}")
        import traceback
        traceback.print_exc()