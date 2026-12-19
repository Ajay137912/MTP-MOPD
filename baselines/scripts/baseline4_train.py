"""Run the unchanged OPD trainer with baseline4-only compact checkpoint storage."""

def install_storage_policy(trainer):
    save_resume = trainer.save_resume_state
    train = trainer.train

    def save_one_resume(*args, **kwargs):
        kwargs['keep'] = 1
        return save_resume(*args, **kwargs)

    def train_compact(cfg):
        if cfg.exp != 'uniform':
            raise ValueError('This entry point is only for baseline4 uniform')
        # Storage settings only. All learning/generation settings pass through.
        cfg.milestone_every_prompts = 1_000_000_000
        cfg.rolling_ckpt_hours = 1_000_000_000.0
        print('[baseline4] Storage: retain latest resume + final; no extra milestone/rolling copies', flush=True)
        return train(cfg)

    trainer.save_resume_state = save_one_resume
    trainer.train = train_compact


def main():
    import opd_train_async as trainer
    install_storage_policy(trainer)
    trainer.main()


if __name__ == '__main__':
    main()
