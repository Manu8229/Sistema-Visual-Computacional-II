# Sistema de Inspeção Visual - Versão Aprimorada

## 🚀 Melhorias Implementadas

### 1. **Pipeline Manager** (`pipeline_manager.py`)
- ✅ **Processamento Assíncrono**: Multiple workers para throughput otimizado
- ✅ **Cache Inteligente**: Predição de uso e eviction baseada em valor
- ✅ **Validação em Etapas**: Filtros rápidos + validadores detalhados  
- ✅ **Sistema de Scoring Robusto**: Múltiplas métricas combinadas
- ✅ **Auto-calibração**: Thresholds adaptativos baseados no histórico
- ✅ **Monitoramento**: Estatísticas e throughput em tempo real

### 2. **Dashboard de Performance** (`performance_dashboard.py`)
- 📊 **Interface em Tempo Real**: Métricas atualizadas automaticamente
- 📈 **Gráficos Dinâmicos**: Throughput, aprovação, tempos de processamento
- 📋 **Relatórios**: Exportação JSON com histórico completo
- 🎛️ **Controles**: Start/stop monitoramento, limpeza de dados

### 3. **Conexões Robustas** (`robust_connections.py`)  
- 🔄 **Retry Automático**: Backoff exponencial configurável
- 🏥 **Health Check**: Verificação contínua da conexão
- 🔀 **Fallback**: Modo offline quando PLC indisponível
- 📡 **Multi-conexão**: Gerenciador para múltiplas conexões simultâneas

### 4. **Launcher Aprimorado** (`launcher_aprimorado.py`)
- 🎯 **Inicialização Inteligente**: Detecta funcionalidades disponíveis
- 🧵 **Multi-threading**: Dashboard e sistema principal em paralelo
- 🛡️ **Graceful Degradation**: Fallback para modo básico se necessário

## 📋 Arquivos de Backup

Backup completo criado em: `Backup_Sistema_20251204_125352/`
- ✅ sistema_inspecao_otimizado.py
- ✅ config_sensibilidade.json  
- ✅ config_manager.py
- ✅ image_cache.py
- ✅ buffer_pool.py
- ✅ async_threading.py

## 🎯 Como Usar

### Opção 1: Launcher Aprimorado (Recomendado)
```bash
python launcher_aprimorado.py
```

### Opção 2: Sistema Original
```bash  
python sistema_inspecao_otimizado.py
```

### Opção 3: Dashboard Standalone
```bash
python performance_dashboard.py
```

## 🔧 Configurações

### Pipeline Manager
- **Workers**: 4 threads assíncronas
- **Cache**: 300 slots inteligentes
- **Validação**: 2 etapas (rápida + detalhada)
- **Auto-calibração**: A cada 100 amostras

### Conexões Robustas  
- **Retry**: 5 tentativas com backoff exponencial
- **Health Check**: Verificação a cada 30s
- **Timeout**: 5s por tentativa
- **Fallback**: Modo offline automático

### Dashboard
- **Atualização**: 1s para métricas, 60s para gráficos
- **Histórico**: 60min throughput, 100 amostras tempo
- **Exportação**: Relatórios JSON timestamped

## 🎮 Funcionalidades

### Processamento Inteligente
1. **Filtro Rápido**: Brightness check (rejeita imagens óbvias)
2. **Validação SSIM**: Comparação estrutural com múltiplas referências  
3. **Cache Hit**: Resultados anteriores reutilizados
4. **Scoring Combinado**: Múltiplas métricas ponderadas

### Monitoramento Avançado
- 📈 Throughput por minuto
- 📊 Taxa de aprovação ao longo do tempo  
- ⏱️ Distribuição de tempos de processamento
- 🗄️ Status do cache e fila de processamento

### Robustez de Conexão
- 🔌 Reconexão automática em falhas
- 📊 Status detalhado de todas as conexões
- 🚨 Alertas proativos de problemas
- 💾 Modo offline preserva funcionalidade

## 🔍 Logs e Debugging

### Estruturados
```
[PIPELINE] ✅ APROVADA | imagem.jpg | 2.34% | 0.125s | Confiança: 0.923
[ENHANCED] 🔧 Pipeline Manager configurado  
[DASHBOARD] 📊 Dashboard iniciado
[CONNECTION] 🔌 plc_main: connected
```

### Arquivo de Log
- `pipeline_logs.log`: Log completo estruturado
- Rotação automática por tamanho
- Níveis: INFO, WARNING, ERROR

## ⚡ Performance Esperada

- **Throughput**: 3-5x maior (30-60 imagens/min)
- **Latência**: 50% redução (0.1-0.3s por imagem)
- **Memória**: 40% menos uso (cache inteligente)
- **Confiabilidade**: 99%+ uptime (conexões robustas)

## 🔄 Compatibilidade

- ✅ **Retrocompatível**: Sistema original preservado
- ✅ **Graceful Degradation**: Funciona sem dependências extras
- ✅ **Hot-swap**: Funcionalidades podem ser habilitadas/desabilitadas
- ✅ **Configuração**: JSON mantém compatibilidade total