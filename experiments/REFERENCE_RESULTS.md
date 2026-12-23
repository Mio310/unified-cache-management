# 3379 八组参考结果

| 并发 | 模式 | 策略 | DRAM token 命中率 | DRAM 完整请求命中率 |
|---:|---|---|---:|---:|
| 4 | direct | SPLI | 68.4295% | 61.5271% |
| 4 | direct | CLOCK | 21.0250% | 11.8674% |
| 4 | layerwise | SPLI | 60.5103% | 53.1518% |
| 4 | layerwise | CLOCK | 6.5037% | 5.2382% |
| 1 | direct | SPLI | 69.0122% | 60.4617% |
| 1 | direct | CLOCK | 17.5065% | 9.7070% |
| 1 | layerwise | SPLI | 61.5381% | 52.6191% |
| 1 | layerwise | CLOCK | 6.5706% | 5.3566% |

配置见 reference_configuration.json，定义和复现命令见 README.md。
