import React from 'react';
import { CLASS_COLORS, IS_BENIGN, ATTACK_SEVERITY } from '../constants';

interface AlertBadgeProps {
  className: string;
  size?: 'sm' | 'md' | 'lg';
  showDot?: boolean;
}

const severityPulse: Record<string, string> = {
  critical: 'animate-pulse',
  high: '',
  medium: '',
  low: '',
};

export const AlertBadge: React.FC<AlertBadgeProps> = ({
  className,
  size = 'md',
  showDot = true,
}) => {
  const isBenign = IS_BENIGN(className);
  const color = CLASS_COLORS[className] || '#94a3b8';
  const severity = ATTACK_SEVERITY[className];
  const pulseClass = severity ? severityPulse[severity] : '';

  const sizeClasses = {
    sm: 'text-xs px-1.5 py-0.5 gap-1',
    md: 'text-xs px-2.5 py-1 gap-1.5',
    lg: 'text-sm px-3 py-1.5 gap-2',
  };

  return (
    <span
      className={`inline-flex items-center rounded font-mono font-semibold ${sizeClasses[size]}`}
      style={{
        backgroundColor: `${color}18`,
        color,
        border: `1px solid ${color}40`,
      }}
    >
      {showDot && (
        <span
          className={`rounded-full flex-shrink-0 ${pulseClass}`}
          style={{
            width: size === 'lg' ? 7 : 6,
            height: size === 'lg' ? 7 : 6,
            backgroundColor: color,
          }}
        />
      )}
      {className}
    </span>
  );
};

export default AlertBadge;
