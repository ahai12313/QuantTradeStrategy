import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import jqdatasdk as jq
from dotenv import load_dotenv

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载环境变量
load_dotenv()

class ShortTermTurtleStrategy:
    """短期海龟交易策略（适应1年数据周期）"""
    
    def __init__(self, window=15, exit_window=7, atr_window=10, 
                 risk_per_trade=0.015, unit_size=0.008):
        # 调整参数适应短期数据
        self.window = window
        self.exit_window = exit_window
        self.atr_window = atr_window
        self.risk_per_trade = risk_per_trade
        self.unit_size = unit_size
        
    def calculate_indicators(self, data):
        """计算技术指标（适应短期数据）"""
        df = data.copy()
        
        # 计算突破通道（使用较短周期）
        df['high_break'] = df['high'].rolling(window=self.window).max().shift(1)
        df['low_break'] = df['low'].rolling(window=self.window).min().shift(1)
        
        # 计算退出通道
        df['high_exit'] = df['high'].rolling(window=self.exit_window).max().shift(1)
        df['low_exit'] = df['low'].rolling(window=self.exit_window).min().shift(1)
        
        # 计算ATR（较短周期）
        df['tr1'] = df['high'] - df['low']
        df['tr2'] = abs(df['high'] - df['close'].shift(1))
        df['tr3'] = abs(df['low'] - df['close'].shift(1))
        df['tr'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
        df['atr'] = df['tr'].rolling(window=self.atr_window).mean()
        
        # 计算短期移动平均线
        df['ma_10'] = df['close'].rolling(window=10).mean()
        df['ma_20'] = df['close'].rolling(window=20).mean()
        
        # 计算相对强弱指标(RSI)
        df['price_change'] = df['close'].diff()
        df['gain'] = np.where(df['price_change'] > 0, df['price_change'], 0)
        df['loss'] = np.where(df['price_change'] < 0, -df['price_change'], 0)
        df['avg_gain'] = df['gain'].rolling(window=14).mean()
        df['avg_loss'] = df['loss'].rolling(window=14).mean()
        df['rs'] = df['avg_gain'] / df['avg_loss']
        df['rsi'] = 100 - (100 / (1 + df['rs']))
        
        return df.dropna()
    
    def generate_signals(self, df):
        """生成交易信号（适应短期数据）"""
        df = df.copy()
        df['signal'] = 0
        df['position'] = 0
        df['stop_loss'] = 0.0
        df['trailing_stop'] = 0.0
        
        position = 0
        entry_price = 0
        atr_value = 0
        
        for i in range(1, len(df)):
            current_high_break = df['high_break'].iloc[i]
            current_low_break = df['low_break'].iloc[i]
            current_high_exit = df['high_exit'].iloc[i]
            current_low_exit = df['low_exit'].iloc[i]
            current_close = df['close'].iloc[i]
            current_atr = df['atr'].iloc[i]
            ma_10 = df['ma_10'].iloc[i]
            ma_20 = df['ma_20'].iloc[i]
            rsi = df['rsi'].iloc[i]
            
            # 多重过滤条件
            trend_filter = ma_10 > ma_20  # 短期趋势向上
            volatility_ok = current_atr > 0 and current_atr/current_close < 0.05  # 波动率适中
            rsi_ok = 30 < rsi < 70  # RSI不在极端区域
            
            if position == 0:
                # 做多信号：突破且满足过滤条件
                if (current_close > current_high_break and 
                    trend_filter and volatility_ok and rsi_ok):
                    df['signal'].iloc[i] = 1
                    position = 1
                    entry_price = current_close
                    atr_value = current_atr
                    df['stop_loss'].iloc[i] = entry_price - 2 * atr_value
                    df['trailing_stop'].iloc[i] = entry_price - 3 * atr_value
                
                # 谨慎做空信号
                elif (current_close < current_low_break and 
                      not trend_filter and volatility_ok and rsi > 60):  # RSI较高时考虑做空
                    df['signal'].iloc[i] = -1
                    position = -1
                    entry_price = current_close
                    atr_value = current_atr
                    df['stop_loss'].iloc[i] = entry_price + 2 * atr_value
                    df['trailing_stop'].iloc[i] = entry_price + 3 * atr_value
            
            elif position == 1:  # 多头持仓
                # 更新跟踪止损（最高价的回撤）
                current_trailing_stop = max(df['trailing_stop'].iloc[i-1], 
                                           df['high'].iloc[max(1,i-10):i+1].max() - 2 * atr_value)
                df['trailing_stop'].iloc[i] = current_trailing_stop
                
                # 止损逻辑
                if current_close <= df['stop_loss'].iloc[i-1] or current_close <= current_trailing_stop:
                    df['signal'].iloc[i] = -1
                    position = 0
                # 退出逻辑
                elif current_close < current_low_exit:
                    df['signal'].iloc[i] = -1
                    position = 0
                else:
                    df['stop_loss'].iloc[i] = df['stop_loss'].iloc[i-1]
            
            elif position == -1:  # 空头持仓
                # 更新跟踪止损
                current_trailing_stop = min(df['trailing_stop'].iloc[i-1], 
                                           df['low'].iloc[max(1,i-10):i+1].min() + 2 * atr_value)
                df['trailing_stop'].iloc[i] = current_trailing_stop
                
                # 止损逻辑
                if current_close >= df['stop_loss'].iloc[i-1] or current_close >= current_trailing_stop:
                    df['signal'].iloc[i] = 1
                    position = 0
                # 退出逻辑
                elif current_close > current_high_exit:
                    df['signal'].iloc[i] = 1
                    position = 0
                else:
                    df['stop_loss'].iloc[i] = df['stop_loss'].iloc[i-1]
            
            df['position'].iloc[i] = position
        
        return df
    
    def backtest(self, data, initial_capital=1000000):
        """回测策略（简化版，适应短期数据）"""
        df = data.copy()
        df['cash'] = initial_capital
        df['holdings_value'] = 0
        df['total_assets'] = initial_capital
        df['daily_return'] = 0.0
        df['trade_return'] = 0.0
        
        cash = initial_capital
        position = 0
        shares = 0
        entry_price = 0
        
        # 交易成本
        commission_rate = 0.0003
        min_commission = 5
        tax_rate = 0.001
        
        trade_log = []
        
        for i in range(1, len(df)):
            # 复制前一日状态
            df['cash'].iloc[i] = cash
            df['holdings_value'].iloc[i] = shares * df['close'].iloc[i]
            df['total_assets'].iloc[i] = cash + df['holdings_value'].iloc[i]
            
            signal = df['signal'].iloc[i]
            current_price = df['close'].iloc[i]
            
            if signal != 0 and position != signal:
                if signal == 1 and position != 1:  # 开多仓
                    # 平空仓（如果有）
                    if position == -1:
                        trade_value = shares * current_price
                        commission = max(trade_value * commission_rate, min_commission)
                        cash += trade_value - commission
                        shares = 0
                    
                    # 计算开仓数量
                    risk_amount = initial_capital * self.risk_per_trade
                    position_size = risk_amount / (2 * df['atr'].iloc[i]) if df['atr'].iloc[i] > 0 else 0
                    shares_to_buy = int(position_size / current_price) if current_price > 0 else 0
                    
                    if shares_to_buy > 0:
                        trade_value = shares_to_buy * current_price
                        commission = max(trade_value * commission_rate, min_commission)
                        
                        if cash >= trade_value + commission:
                            cash -= trade_value + commission
                            shares = shares_to_buy
                            position = 1
                            entry_price = current_price
                            
                            trade_log.append({
                                'date': df.index[i],
                                'action': 'BUY',
                                'price': current_price,
                                'shares': shares_to_buy,
                                'type': 'LONG'
                            })
                
                elif signal == -1 and position != -1:  # 开空仓或平多仓
                    # 平多仓（如果有）
                    if position == 1:
                        trade_value = shares * current_price
                        commission = max(trade_value * commission_rate, min_commission)
                        tax = trade_value * tax_rate
                        cash += trade_value - commission - tax
                        
                        # 记录交易收益
                        trade_return_pct = (current_price - entry_price) / entry_price if entry_price > 0 else 0
                        df['trade_return'].iloc[i] = trade_return_pct
                        
                        trade_log.append({
                            'date': df.index[i],
                            'action': 'SELL',
                            'price': current_price,
                            'shares': shares,
                            'type': 'LONG',
                            'return': trade_return_pct
                        })
                        
                        shares = 0
                        position = 0
                    
                    # 开空仓（简化处理，A股融券复杂）
                    if position == 0:
                        # 这里简化处理，实际A股做空需要融券
                        position = -1
                        trade_log.append({
                            'date': df.index[i],
                            'action': 'SHORT',
                            'price': current_price,
                            'type': 'SHORT'
                        })
            
            # 更新资产价值
            df['holdings_value'].iloc[i] = shares * current_price
            df['total_assets'].iloc[i] = cash + df['holdings_value'].iloc[i]
            if i > 0 and df['total_assets'].iloc[i-1] > 0:
                df['daily_return'].iloc[i] = (df['total_assets'].iloc[i] / df['total_assets'].iloc[i-1]) - 1
        
        # 记录交易日志
        self.trade_log = trade_log
        return df
    
    def calculate_performance(self, df):
        """计算绩效指标"""
        if len(df) == 0:
            return {}
        
        # 基本收益率指标
        total_return = (df['total_assets'].iloc[-1] / df['total_assets'].iloc[0]) - 1
        days = (df.index[-1] - df.index[0]).days
        annual_return = (1 + total_return) ** (252 / days) - 1 if days > 0 else 0
        
        # 买入持有对比
        bh_return = (df['close'].iloc[-1] / df['close'].iloc[0]) - 1
        bh_annual = (1 + bh_return) ** (252 / days) - 1 if days > 0 else 0
        
        # 波动率指标
        volatility = df['daily_return'].std() * np.sqrt(252) if len(df) > 1 else 0
        
        # 风险调整收益
        risk_free_rate = 0.03
        sharpe_ratio = (annual_return - risk_free_rate) / volatility if volatility > 0 else 0
        
        # 回撤分析
        df['cummax'] = df['total_assets'].cummax()
        df['drawdown'] = (df['cummax'] - df['total_assets']) / df['cummax']
        max_drawdown = df['drawdown'].max()
        
        # 交易分析
        trades = [t for t in self.trade_log if t['action'] in ['SELL']]
        winning_trades = [t for t in trades if 'return' in t and t['return'] > 0]
        win_rate = len(winning_trades) / len(trades) if len(trades) > 0 else 0
        
        # 平均盈亏比
        if len(trades) > 0:
            avg_win = np.mean([t['return'] for t in winning_trades]) if winning_trades else 0
            losing_trades = [t for t in trades if 'return' in t and t['return'] <= 0]
            avg_loss = np.mean([t['return'] for t in losing_trades]) if losing_trades else 0
            profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
        else:
            profit_factor = 0
        
        performance = {
            '总收益率': f"{total_return:.2%}",
            '年化收益率': f"{annual_return:.2%}",
            '买入持有收益': f"{bh_return:.2%}",
            '买入持有年化': f"{bh_annual:.2%}",
            '年化波动率': f"{volatility:.2%}",
            '夏普比率': f"{sharpe_ratio:.2f}",
            '最大回撤': f"{max_drawdown:.2%}",
            '胜率': f"{win_rate:.2%}",
            '交易次数': len(trades),
            '数据天数': days
        }
        
        return performance

def get_tongling_short_term_data():
    """获取铜陵有色金属短期数据（2024-08-22至2025-08-29）"""
    username = os.getenv('JQ_USERNAME')
    password = os.getenv('JQ_PASSWORD')
    
    if not username or not password:
        print("请设置JQ_USERNAME和JQ_PASSWORD环境变量")
        return None, None
    
    try:
        jq.auth(username, password)
        print("聚宽认证成功")
    except Exception as e:
        print(f"聚宽认证失败: {e}")
        return None, None
    
    stock_code = '000630.XSHE'
    
    try:
        # 使用账号权限允许的日期范围
        start_date = '2024-08-22'
        end_date = '2025-08-29'
        
        data = jq.get_price(
            stock_code, 
            start_date=start_date, 
            end_date=end_date, 
            frequency='daily',
            fields=['open', 'high', 'low', 'close', 'volume']
        )
        
        if len(data) == 0:
            print("未获取到数据，请检查日期范围")
            return None, None
        
        stock_info = jq.get_security_info(stock_code)
        print(f"成功获取 {stock_info.display_name}({stock_code}) 数据")
        print(f"数据范围: {data.index[0]} 到 {data.index[-1]}")
        print(f"总交易日: {len(data)}")
        
        return data, stock_info.display_name
        
    except Exception as e:
        print(f"获取数据失败: {e}")
        return None, None

def analyze_short_term_performance():
    """分析短期表现"""
    print("=" * 60)
    print("铜陵有色金属(000630)短期海龟策略分析")
    print("数据期间: 2024-08-22 至 2025-08-29")
    print("=" * 60)
    
    # 获取数据
    data, stock_name = get_tongling_short_term_data()
    if data is None:
        print("无法获取数据，退出程序")
        return
    
    # 创建适应短期数据的策略
    strategy = ShortTermTurtleStrategy(
        window=15,      # 较短突破窗口
        exit_window=7,  # 较短退出窗口
        atr_window=10,  # 较短ATR窗口
        risk_per_trade=0.015,  # 较小风险
        unit_size=0.008         # 较小单位规模
    )
    
    # 计算技术指标
    print("\n1. 计算技术指标...")
    data_with_indicators = strategy.calculate_indicators(data)
    
    # 生成交易信号
    print("2. 生成交易信号...")
    data_with_signals = strategy.generate_signals(data_with_indicators)
    
    # 执行回测
    print("3. 执行回测...")
    backtest_results = strategy.backtest(data_with_signals, initial_capital=1000000)
    
    # 计算绩效指标
    print("4. 计算绩效指标...")
    performance = strategy.calculate_performance(backtest_results)
    
    # 打印绩效报告
    print("\n" + "=" * 60)
    print(f"{stock_name}(000630) 短期海龟策略绩效报告")
    print("=" * 60)
    
    for key, value in performance.items():
        print(f"{key:.<15}{value:>15}")
    
    # 打印交易记录
    if hasattr(strategy, 'trade_log') and strategy.trade_log:
        print(f"\n交易记录 (共{len([t for t in strategy.trade_log if t['action'] == 'SELL'])}笔):")
        for i, trade in enumerate(strategy.trade_log):
            if trade['action'] == 'SELL' and 'return' in trade:
                return_str = f"{trade['return']:+.2%}"
                print(f"  {trade['date'].strftime('%Y-%m-%d')} {trade['action']} {trade['type']} "
                      f"价格: {trade['price']:.2f} 收益: {return_str}")
    
    # 绘制图表 - 图表文本使用英文
    plot_short_term_analysis(data, backtest_results, stock_name)
    
    # 保存结果
    backtest_results.to_csv(f'铜陵有色金属_短期海龟策略_{datetime.now().strftime("%Y%m%d")}.csv')
    print(f"\n详细结果已保存至: 铜陵有色金属_短期海龟策略_{datetime.now().strftime('%Y%m%d')}.csv")

def plot_short_term_analysis(data, results, stock_name):
    """绘制短期分析图表 - 图表文本使用英文"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'{stock_name} Short-term Turtle Strategy Analysis (2024-08-22 to 2025-08-29)', fontsize=16, fontweight='bold')
    
    # 1. 价格和交易信号
    ax1 = axes[0, 0]
    ax1.plot(data.index, data['close'], label='Close Price', linewidth=1.5, color='#1f77b4')
    
    # 标记交易信号
    buy_signals = results[results['signal'] == 1]
    sell_signals = results[results['signal'] == -1]
    
    ax1.scatter(buy_signals.index, buy_signals['close'], 
                color='red', marker='^', s=60, label='Buy', alpha=0.8)
    ax1.scatter(sell_signals.index, sell_signals['close'], 
                color='green', marker='v', s=60, label='Sell', alpha=0.8)
    
    ax1.set_title('Price and Trading Signals')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 策略净值曲线
    ax2 = axes[0, 1]
    bh_value = (data['close'] / data['close'].iloc[0]) * 1000000
    ax2.plot(results.index, results['total_assets'], 
             label='Strategy Equity', linewidth=2, color='#ff7f0e')
    ax2.plot(data.index, bh_value, label='Buy & Hold', linewidth=1.5, 
             linestyle='--', color='#1f77b4')
    ax2.set_title('Strategy Equity vs Buy & Hold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 回撤分析
    ax3 = axes[1, 0]
    ax3.fill_between(results.index, results['drawdown'] * 100, 0, 
                     alpha=0.6, color='red', label='Drawdown')
    ax3.plot(results.index, results['drawdown'] * 100, color='darkred', linewidth=1)
    ax3.set_title('Capital Drawdown (%)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 技术指标
    ax4 = axes[1, 1]
    ax4.plot(results.index, results['rsi'], label='RSI', color='purple', linewidth=1)
    ax4.axhline(y=70, color='red', linestyle='--', alpha=0.5, label='Overbought')
    ax4.axhline(y=30, color='green', linestyle='--', alpha=0.5, label='Oversold')
    ax4.set_title('RSI Indicator')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 额外：月度表现
    plot_monthly_performance(results, stock_name)

def plot_monthly_performance(results, stock_name):
    """绘制月度表现 - 图表文本使用英文"""
    monthly_returns = results['total_assets'].resample('M').last().pct_change().dropna()
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(monthly_returns)), monthly_returns * 100, 
                   color=['green' if x > 0 else 'red' for x in monthly_returns])
    
    # 添加数值标签
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom' if height > 0 else 'top')
    
    plt.title(f'{stock_name} Monthly Returns (%)')
    plt.xlabel('Month')
    plt.ylabel('Return (%)')
    plt.xticks(range(len(monthly_returns)), [ts.strftime('%Y-%m') for ts in monthly_returns.index])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # 执行短期分析
    analyze_short_term_performance()
    
    print("\n" + "=" * 60)
    print("短期策略注意事项:")
    print("1. 基于1年数据的策略需要更严格的风险控制")
    print("2. 短期策略交易频率可能较高，注意交易成本")
    print("3. 建议结合更长期趋势判断")
    print("=" * 60)