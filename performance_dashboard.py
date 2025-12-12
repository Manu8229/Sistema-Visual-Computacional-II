"""
Monitor de Performance - Sistema de Inspeção Visual
==================================================
Dashboard em tempo real para monitoramento da pipeline
"""

import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from datetime import datetime, timedelta
import threading
import time
from collections import deque
import json

class PerformanceDashboard:
    """Dashboard em tempo real para monitoramento"""
    
    def __init__(self, pipeline_manager=None):
        self.pipeline_manager = pipeline_manager
        self.root = tk.Tk()
        self.root.title("Sistema de Inspeção Visual - Monitor de Performance")
        self.root.geometry("1200x800")
        
        # Dados históricos
        self.throughput_history = deque(maxlen=60)  # Últimos 60 minutos
        self.approval_history = deque(maxlen=60)
        self.processing_time_history = deque(maxlen=100)  # Últimas 100 amostras
        
        # Variáveis de interface
        self.is_monitoring = False
        self.setup_ui()
        self.setup_plots()
        
    def setup_ui(self):
        """Configura interface do usuário"""
        # Frame principal
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Status geral
        status_frame = ttk.LabelFrame(main_frame, text="Status do Sistema", padding=10)
        status_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Métricas em tempo real
        metrics_frame = ttk.Frame(status_frame)
        metrics_frame.pack(fill=tk.X)
        
        # Labels de métricas
        self.total_processed_var = tk.StringVar(value="0")
        self.approval_rate_var = tk.StringVar(value="0%")
        self.throughput_var = tk.StringVar(value="0/min")
        self.avg_time_var = tk.StringVar(value="0.0s")
        self.queue_size_var = tk.StringVar(value="0")
        self.cache_size_var = tk.StringVar(value="0")
        
        ttk.Label(metrics_frame, text="Total Processado:").grid(row=0, column=0, sticky='w', padx=5)
        ttk.Label(metrics_frame, textvariable=self.total_processed_var, font=('Arial', 12, 'bold')).grid(row=0, column=1, sticky='w', padx=5)
        
        ttk.Label(metrics_frame, text="Taxa de Aprovação:").grid(row=0, column=2, sticky='w', padx=5)
        ttk.Label(metrics_frame, textvariable=self.approval_rate_var, font=('Arial', 12, 'bold')).grid(row=0, column=3, sticky='w', padx=5)
        
        ttk.Label(metrics_frame, text="Throughput:").grid(row=1, column=0, sticky='w', padx=5)
        ttk.Label(metrics_frame, textvariable=self.throughput_var, font=('Arial', 12, 'bold')).grid(row=1, column=1, sticky='w', padx=5)
        
        ttk.Label(metrics_frame, text="Tempo Médio:").grid(row=1, column=2, sticky='w', padx=5)
        ttk.Label(metrics_frame, textvariable=self.avg_time_var, font=('Arial', 12, 'bold')).grid(row=1, column=3, sticky='w', padx=5)
        
        ttk.Label(metrics_frame, text="Fila:").grid(row=2, column=0, sticky='w', padx=5)
        ttk.Label(metrics_frame, textvariable=self.queue_size_var, font=('Arial', 12, 'bold')).grid(row=2, column=1, sticky='w', padx=5)
        
        ttk.Label(metrics_frame, text="Cache:").grid(row=2, column=2, sticky='w', padx=5)
        ttk.Label(metrics_frame, textvariable=self.cache_size_var, font=('Arial', 12, 'bold')).grid(row=2, column=3, sticky='w', padx=5)
        
        # Controles
        control_frame = ttk.Frame(status_frame)
        control_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.start_button = ttk.Button(control_frame, text="Iniciar Monitoramento", command=self.toggle_monitoring)
        self.start_button.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(control_frame, text="Salvar Relatório", command=self.save_report).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Limpar Histórico", command=self.clear_history).pack(side=tk.LEFT, padx=5)
        
        # Frame para gráficos
        self.plots_frame = ttk.Frame(main_frame)
        self.plots_frame.pack(fill=tk.BOTH, expand=True)
        
    def setup_plots(self):
        """Configura gráficos de monitoramento"""
        # Figura com subplots
        self.fig, ((self.ax1, self.ax2), (self.ax3, self.ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        self.fig.suptitle("Monitor de Performance - Sistema de Inspeção Visual")
        
        # Canvas para matplotlib
        self.canvas = FigureCanvasTkAgg(self.fig, self.plots_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Configurar subplots
        self.ax1.set_title("Throughput (imagens/min)")
        self.ax1.set_xlabel("Tempo (min)")
        self.ax1.set_ylabel("Imagens/min")
        
        self.ax2.set_title("Taxa de Aprovação (%)")
        self.ax2.set_xlabel("Tempo (min)")
        self.ax2.set_ylabel("Aprovação %")
        
        self.ax3.set_title("Tempo de Processamento")
        self.ax3.set_xlabel("Amostra")
        self.ax3.set_ylabel("Tempo (s)")
        
        self.ax4.set_title("Distribuição de Tempos")
        self.ax4.set_xlabel("Tempo (s)")
        self.ax4.set_ylabel("Frequência")
        
        plt.tight_layout()
        self.canvas.draw()
        
    def toggle_monitoring(self):
        """Liga/desliga monitoramento"""
        if not self.is_monitoring:
            self.is_monitoring = True
            self.start_button.config(text="Parar Monitoramento")
            self.monitoring_thread = threading.Thread(target=self.monitoring_loop, daemon=True)
            self.monitoring_thread.start()
        else:
            self.is_monitoring = False
            self.start_button.config(text="Iniciar Monitoramento")
    
    def monitoring_loop(self):
        """Loop principal de monitoramento"""
        while self.is_monitoring:
            try:
                if self.pipeline_manager:
                    stats = self.pipeline_manager.get_stats()
                    self.update_metrics(stats)
                else:
                    # Dados simulados para teste
                    stats = self.generate_mock_stats()
                    self.update_metrics(stats)
                
                self.root.after(0, self.update_plots)
                time.sleep(1)  # Atualizar a cada segundo
                
            except Exception as e:
                print(f"Erro no monitoramento: {e}")
                time.sleep(1)
    
    def generate_mock_stats(self):
        """Gera dados simulados para teste"""
        import random
        return {
            'total_processed': random.randint(100, 1000),
            'approved_count': random.randint(80, 950),
            'rejected_count': random.randint(5, 100),
            'approval_rate': random.uniform(85, 98),
            'avg_processing_time': random.uniform(0.1, 2.0),
            'throughput_per_minute': random.randint(30, 60),
            'error_count': random.randint(0, 5),
            'cache_size': random.randint(50, 200),
            'queue_size': random.randint(0, 10)
        }
    
    def update_metrics(self, stats):
        """Atualiza métricas na interface"""
        self.total_processed_var.set(str(stats.get('total_processed', 0)))
        self.approval_rate_var.set(f"{stats.get('approval_rate', 0):.1f}%")
        self.throughput_var.set(f"{stats.get('throughput_per_minute', 0)}/min")
        self.avg_time_var.set(f"{stats.get('avg_processing_time', 0):.2f}s")
        self.queue_size_var.set(str(stats.get('queue_size', 0)))
        self.cache_size_var.set(str(stats.get('cache_size', 0)))
        
        # Adicionar dados ao histórico
        current_time = datetime.now()
        self.throughput_history.append((current_time, stats.get('throughput_per_minute', 0)))
        self.approval_history.append((current_time, stats.get('approval_rate', 0)))
        self.processing_time_history.append(stats.get('avg_processing_time', 0))
    
    def update_plots(self):
        """Atualiza gráficos"""
        try:
            # Limpar plots
            self.ax1.clear()
            self.ax2.clear()
            self.ax3.clear()
            self.ax4.clear()
            
            # Plot 1: Throughput
            if self.throughput_history:
                times, throughputs = zip(*self.throughput_history)
                minutes_ago = [(datetime.now() - t).total_seconds() / 60 for t in times]
                self.ax1.plot(minutes_ago, throughputs, 'b-', linewidth=2)
                self.ax1.set_title("Throughput (imagens/min)")
                self.ax1.set_xlabel("Minutos atrás")
                self.ax1.set_ylabel("Imagens/min")
                self.ax1.grid(True, alpha=0.3)
                self.ax1.invert_xaxis()
            
            # Plot 2: Taxa de aprovação
            if self.approval_history:
                times, approvals = zip(*self.approval_history)
                minutes_ago = [(datetime.now() - t).total_seconds() / 60 for t in times]
                self.ax2.plot(minutes_ago, approvals, 'g-', linewidth=2)
                self.ax2.set_title("Taxa de Aprovação (%)")
                self.ax2.set_xlabel("Minutos atrás")
                self.ax2.set_ylabel("Aprovação %")
                self.ax2.grid(True, alpha=0.3)
                self.ax2.invert_xaxis()
                self.ax2.set_ylim(0, 100)
            
            # Plot 3: Tempo de processamento
            if self.processing_time_history:
                times_data = list(self.processing_time_history)
                self.ax3.plot(times_data, 'r-', linewidth=1)
                self.ax3.set_title("Tempo de Processamento")
                self.ax3.set_xlabel("Amostra")
                self.ax3.set_ylabel("Tempo (s)")
                self.ax3.grid(True, alpha=0.3)
            
            # Plot 4: Histograma de tempos
            if len(self.processing_time_history) > 10:
                times_data = list(self.processing_time_history)
                self.ax4.hist(times_data, bins=20, alpha=0.7, color='purple', edgecolor='black')
                self.ax4.set_title("Distribuição de Tempos")
                self.ax4.set_xlabel("Tempo (s)")
                self.ax4.set_ylabel("Frequência")
                self.ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            self.canvas.draw()
            
        except Exception as e:
            print(f"Erro ao atualizar plots: {e}")
    
    def save_report(self):
        """Salva relatório de performance"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"relatorio_performance_{timestamp}.json"
            
            report = {
                'timestamp': datetime.now().isoformat(),
                'throughput_history': [(t.isoformat(), v) for t, v in self.throughput_history],
                'approval_history': [(t.isoformat(), v) for t, v in self.approval_history],
                'processing_times': list(self.processing_time_history),
                'summary': {
                    'avg_throughput': np.mean([v for _, v in self.throughput_history]) if self.throughput_history else 0,
                    'avg_approval_rate': np.mean([v for _, v in self.approval_history]) if self.approval_history else 0,
                    'avg_processing_time': np.mean(self.processing_time_history) if self.processing_time_history else 0,
                    'samples_count': len(self.processing_time_history)
                }
            }
            
            with open(filename, 'w') as f:
                json.dump(report, f, indent=2)
            
            print(f"Relatório salvo: {filename}")
            
        except Exception as e:
            print(f"Erro ao salvar relatório: {e}")
    
    def clear_history(self):
        """Limpa histórico de dados"""
        self.throughput_history.clear()
        self.approval_history.clear()
        self.processing_time_history.clear()
        self.update_plots()
        print("Histórico limpo")
    
    def run(self):
        """Inicia dashboard"""
        self.root.mainloop()

if __name__ == "__main__":
    # Teste do dashboard
    dashboard = PerformanceDashboard()
    dashboard.run()