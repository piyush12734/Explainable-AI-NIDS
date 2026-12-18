import React from 'react';
import { TrendingUp, TrendingDown, Minus } from 'lucide-react';

interface StatCardProps {
  label: string;
  value: string | number;
  subvalue?: string;
  change?: number; // positive = up, negative = down
  icon?: React.ReactNode;
  accentColor?: 'cyan' | 'red' | 'green' | 'yellow' | 'purple';
  loading?: boolean;
  offline?: boolean;
}

const accentMap = {
  cyan: 'text-cyan-400 border-cyan-400/30 bg-cyan-400/5',
  red: 'text-red-400 border-red-400/30 bg-red-400/5',
  green: 'text-green-400 border-green-400/30 bg-green-400/5',
  yellow: 'text-yellow-400 border-yellow-400/30 bg-yellow-400/5',
  purple: 'text-purple-400 border-purple-400/30 bg-purple-400/5',
};

export const StatCard: React.FC<StatCardProps> = ({
  label,
  value,
  subvalue,
  change,
  icon,
  accentColor = 'cyan',
  loading = false,
  offline = false,
}) => {
  const accent = accentMap[accentColor];

  return (
    <div className={`rounded-lg border bg-slate-900 p-5 ${accent} relative overflow-hidden`}>
      <div className="flex items-start justify-between mb-3">
        <span className="text-xs font-semibold tracking-widest text-slate-400 uppercase">{label}</span>
        {icon && <span className={`${accent.split(' ')[0]}`}>{icon}</span>}
      </div>

      {loading ? (
        <div className="h-8 w-32 rounded bg-slate-700 animate-pulse" />
      ) : offline ? (
        <div className="text-slate-500 font-mono text-sm">Backend Offline</div>
      ) : (
        <>
          <div className={`font-mono text-3xl font-bold ${accent.split(' ')[0]} tracking-tight`}>
            {value}
          </div>
          {subvalue && (
            <div className="mt-1 text-xs text-slate-400 font-mono">{subvalue}</div>
          )}
          {change !== undefined && (
            <div className={`mt-2 flex items-center gap-1 text-xs font-mono ${
              change > 0 ? 'text-red-400' : change < 0 ? 'text-green-400' : 'text-slate-400'
            }`}>
              {change > 0 ? <TrendingUp size={12} /> : change < 0 ? <TrendingDown size={12} /> : <Minus size={12} />}
              <span>{Math.abs(change).toFixed(1)}%</span>
            </div>
          )}
        </>
      )}

      {/* Decorative corner accent */}
      <div className={`absolute -bottom-6 -right-6 w-20 h-20 rounded-full opacity-5 ${accent.split(' ')[0].replace('text-', 'bg-')}`} />
    </div>
  );
};

export default StatCard;
