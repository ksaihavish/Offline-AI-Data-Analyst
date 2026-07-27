import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import { EmptyState } from '../components/EmptyState';
import { MessageBox } from '../components/MessageBox';
import { Transcript } from '../components/Transcript';

describe('EmptyState', () => {
  it('offers the sample dataset one click away', () => {
    const onSample = vi.fn();
    render(<EmptyState busy={false} onFile={vi.fn()} onSample={onSample} error={null} />);
    fireEvent.click(screen.getByText(/sample sales dataset/i));
    expect(onSample).toHaveBeenCalledOnce();
  });

  it('shows a designed drop hint, not a spinner', () => {
    render(<EmptyState busy={false} onFile={vi.fn()} onSample={vi.fn()} error={null} />);
    expect(screen.getByText(/drop a dataset/i)).toBeInTheDocument();
  });
});

describe('MessageBox', () => {
  it('disables send with an explanation when empty', () => {
    render(
      <MessageBox
        datasetName="sales.csv"
        activeFilters={[{ label: 'outliers removed', lift_message: 'keep the outliers' }]}
        busy={false}
        modelOffline={false}
        onSend={vi.fn()}
        onDismissFilter={vi.fn()}
      />,
    );
    const button = screen.getByRole('button', { name: /send/i });
    expect(button).toBeDisabled();
    expect(button).toHaveAttribute('title', expect.stringMatching(/type a question/i));
  });

  it('lifts a filter when its chip is dismissed', () => {
    const onDismiss = vi.fn();
    render(
      <MessageBox
        datasetName="sales.csv"
        activeFilters={[{ label: 'outliers removed', lift_message: 'keep the outliers' }]}
        busy={false}
        modelOffline={false}
        onSend={vi.fn()}
        onDismissFilter={onDismiss}
      />,
    );
    fireEvent.click(screen.getByLabelText(/remove outliers removed/i));
    expect(onDismiss).toHaveBeenCalledWith('keep the outliers');
  });
});

describe('Transcript pending bubble', () => {
  it('renders stage progress rather than a bare spinner', () => {
    render(
      <Transcript
        turns={[]}
        pending={{ stages: ['profiling', 'planning'], reply: '' }}
        pinnedTurnId={null}
        onPin={vi.fn()}
        onQuickReply={vi.fn()}
      />,
    );
    expect(screen.getByText('planning')).toBeInTheDocument();
    expect(screen.getByText('computing')).toBeInTheDocument();
  });
});
