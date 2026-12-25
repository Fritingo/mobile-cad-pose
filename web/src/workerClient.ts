import type {
  WorkerInitProgress,
  WorkerMethod,
  WorkerOutboundMessage,
  WorkerProgressMessage,
  WorkerRequest,
  WorkerRequestMap,
  WorkerResponseMap,
} from './types';

function isProgressMessage(msg: WorkerOutboundMessage): msg is WorkerProgressMessage {
  return 'type' in msg && msg.type === 'progress';
}

interface PendingCall {
  resolve: (v: unknown) => void;
  reject: (e: Error) => void;
  onProgress?: (progress: WorkerInitProgress) => void;
}

export class PoseWorkerClient {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, PendingCall>();

  constructor() {
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), {
      type: 'module',
    });
    this.worker.onmessage = (event: MessageEvent<WorkerOutboundMessage>) => {
      const msg = event.data;
      if (isProgressMessage(msg)) {
        const entry = this.pending.get(msg.id);
        entry?.onProgress?.(msg.progress);
        return;
      }
      const entry = this.pending.get(msg.id);
      if (!entry) return;
      this.pending.delete(msg.id);
      if (msg.ok) {
        entry.resolve(msg.result);
      } else {
        entry.reject(new Error(msg.error ?? 'Worker error'));
      }
    };
    this.worker.onerror = (event) => {
      const err = new Error(event.message || 'Worker crashed');
      for (const [, entry] of this.pending) {
        entry.reject(err);
      }
      this.pending.clear();
    };
  }

  call<M extends WorkerMethod>(
    method: M,
    payload: WorkerRequestMap[M],
    transfer?: Transferable[],
    onProgress?: (progress: WorkerInitProgress) => void,
  ): Promise<WorkerResponseMap[M]> {
    const id = this.nextId++;
    const req: WorkerRequest<M> = { id, method, payload };
    return new Promise<WorkerResponseMap[M]>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
        onProgress,
      });
      if (transfer && transfer.length > 0) {
        this.worker.postMessage(req, transfer);
      } else {
        this.worker.postMessage(req);
      }
    });
  }

  terminate(): void {
    this.worker.terminate();
    this.pending.clear();
  }
}
