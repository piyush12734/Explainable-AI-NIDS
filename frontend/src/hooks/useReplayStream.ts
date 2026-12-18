import { useState, useEffect, useRef, useCallback } from 'react';
import type { ReplayEvent, ReplayStats } from '../types';

const WS_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000')
  .replace(/^http/, 'ws') + '/ws/replay';

export type WsStatus = 'disconnected' | 'connecting' | 'connected' | 'error';

interface UseReplayStreamResult {
  status: WsStatus;
  events: ReplayEvent[];
  stats: ReplayStats;
  connect: () => void;
  disconnect: () => void;
  clearEvents: () => void;
}

const DEFAULT_STATS: ReplayStats = {
  processed: 0,
  benign: 0,
  attacks: 0,
  attack_rate: 0,
};

const MAX_EVENTS = 200;

export function useReplayStream(): UseReplayStreamResult {
  const [status, setStatus] = useState<WsStatus>('disconnected');
  const [events, setEvents] = useState<ReplayEvent[]>([]);
  const [stats, setStats] = useState<ReplayStats>(DEFAULT_STATS);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;
    setStatus('connecting');
    try {
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;

      ws.onopen = () => setStatus('connected');

      ws.onmessage = (e) => {
        try {
          const event: ReplayEvent = JSON.parse(e.data);
          if (event.type === 'stats' && event.stats) {
            setStats(event.stats);
          } else if (event.type === 'flow') {
            setEvents(prev => {
              const next = [event, ...prev];
              return next.slice(0, MAX_EVENTS);
            });
          } else if (event.type === 'status') {
            // status update, no additional state change needed
          }
        } catch {}
      };

      ws.onclose = () => {
        setStatus('disconnected');
        wsRef.current = null;
      };

      ws.onerror = () => {
        setStatus('error');
        ws.close();
      };
    } catch {
      setStatus('error');
    }
  }, []);

  const disconnect = useCallback(() => {
    if (reconnectTimer.current) clearTimeout(reconnectTimer.current);
    wsRef.current?.close();
    wsRef.current = null;
    setStatus('disconnected');
  }, []);

  const clearEvents = useCallback(() => {
    setEvents([]);
    setStats(DEFAULT_STATS);
  }, []);

  useEffect(() => {
    return () => {
      disconnect();
    };
  }, [disconnect]);

  return { status, events, stats, connect, disconnect, clearEvents };
}
