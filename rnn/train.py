"""Derived from Model Training Code.ipynb, cells 8–10; numerical model preserved from source notebook."""

import os
import json
from pathlib import Path
from .training_model import *

# Main training script
if __name__ == '__main__':

    # =========================
    # Parameters
    # =========================

    import argparse
    parser = argparse.ArgumentParser(description="Train original continuous-time RNN")
    parser.add_argument("--condition", required=True, choices=["baseline_trans", "baseline_pers", "baseline_mix", "attention_trans", "suppression_pers", "full"])
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--eval-interval", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-root", type=Path, default=Path("runs"))
    cli = parser.parse_args()
    if cli.epochs < 1 or cli.eval_interval < 1:
        parser.error("epochs and eval interval must be positive")
    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cli.seed)
    conditions = {
        "baseline_trans": (0, False, False),
        "baseline_pers": (1, False, False),
        "baseline_mix": (2, False, False),
        "attention_trans": (0, True, False),
        "suppression_pers": (1, False, True),
        "full": (2, True, True),
    }
    Visualinputsize = 50
    NCut = 50
    TotN = 100
    CDinputsize = 2
    hiddensize = TotN

    visualRange = 100
    stiDelay = 50

    gammaInput = False
    step_cd = False
    SacSupress = False

    saccde_onset = 160 #300
    visual_sigma = 5
    input_pattern = 2

    useAtt = False
    W_att = 0.8
    sigma_att = 15

    lr = 1e-3
    validation_split = 0.1
    shuffle_dataset = True
    batch_size = 64
    Train_start = 0

    input_pattern, useAtt, SacSupress = conditions[cli.condition]
    n_epochs = cli.epochs
    eval_interval = cli.eval_interval

    save_folder = str(cli.results_root / ("cpkt_" + cli.condition))
    img_folder = str(cli.results_root / ("img_" + cli.condition))
    if Path(save_folder).exists() and any(Path(save_folder).iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing run: {save_folder}")

    os.makedirs(save_folder, exist_ok=True)
    os.makedirs(img_folder, exist_ok=True)

    (Path(save_folder) / "run_config.json").write_text(json.dumps({"condition": cli.condition, "input_pattern": input_pattern, "attention": useAtt, "suppression": SacSupress, "seed": cli.seed, "epochs": n_epochs, "eval_interval": eval_interval, "learning_rate": lr, "batch_size": batch_size}, indent=2))

    # =========================
    # Model and dataset
    # =========================

    model = RNNNet(
        TotN,
        CDinputsize,
        hiddensize,
        useAtt=useAtt,
        useSup=SacSupress,
        W_att=W_att,
        sigma_att=sigma_att
    )

    dataset = predicStim(
        NCut,
        TotN,
        visualRange,
        saccde_onset,
        input_pattern,
        visual_sigma,
        stiDelay,
        gammaInput,
        step_cd,
        sacDur=50,
        sacAmp=25.0
    )

    dataset_size = len(dataset)
    indices = list(range(dataset_size))

    split = int(np.floor(validation_split * dataset_size))

    if shuffle_dataset:
        np.random.shuffle(indices)

    train_indices, val_indices = indices[split:], indices[:split]

    train_sampler = SubsetRandomSampler(train_indices)
    valid_sampler = SubsetRandomSampler(val_indices)

    trainloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=train_sampler
    )

    testloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=valid_sampler
    )

    # =========================
    # Training setup
    # =========================

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    print(model.input2h.weight)
    print(model.input2h.weight.requires_grad)

    optimizer = optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=0.001
    )

    criterion = nn.MSELoss()

    gloab_iter = 0
    tot_loss = []

    k_history = []
    epoch_history = []

    train_mse_history = []
    test_mse_history = []
    eval_epochs = []

    print("Model weight sum:", sum(p.sum().item() for p in model.parameters()))

    # =========================
    # Training loop
    # =========================

    for epoch in range(Train_start, n_epochs):

        for k, (stim, target, attPos) in enumerate(trainloader):

            model.train()

            stim = stim.to(device)
            target = target.to(device).float()

            stim = stim.transpose(1, 0)
            target = target.transpose(1, 0)

            attPos = attPos.transpose(1, 0)
            attPos = attPos.numpy()

            gloab_iter += 1

            output, rec = model(stim, attPos)

            loss = criterion(output[stiDelay:], target[stiDelay:])

            tot_loss.append(loss.item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Save k history
            with torch.no_grad():
                k_history.append(model.k.item())
                epoch_history.append(epoch)

            np.save(
                os.path.join(save_folder, 'k_history.npy'),
                np.array(k_history)
            )

            np.save(
                os.path.join(save_folder, 'epoch_history.npy'),
                np.array(epoch_history)
            )

            # =========================
            # Evaluation
            # =========================

            if epoch % eval_interval == 0 and k % 3 == 0:

                model.eval()

                with torch.no_grad():

                    sample_test = next(iter(testloader))
                    stim_, target_, attPos_ = sample_test

                    attPos_ = attPos_.numpy()

                    stim_ = stim_.to(device)
                    target_ = target_.to(device).float()

                    stim_ = stim_.transpose(1, 0)
                    target_ = target_.transpose(1, 0)
                    attPos_ = attPos_.transpose(1, 0)

                    o1_, _ = model(stim_, attPos_)

                    test_loss = criterion(o1_, target_)

                    train_mse_history.append(loss.item())
                    test_mse_history.append(test_loss.item())
                    eval_epochs.append(epoch)

                    save_tar1 = o1_.transpose(1, 0)
                    save_target = target_.transpose(1, 0)
                    save_input = stim_.transpose(1, 0)
                    save_output = output.transpose(1, 0)

                extent = [
                    -visualRange/2,       # x left
                    visualRange/2,        # x right
                    save_target.shape[1], # y bottom
                    0                     # y top
                ]
                # =========================
                # Save target images
                # =========================

                n_show = min(len(save_target), 20)

                fig1, axs1 = plt.subplots(nrows=2, ncols=10, figsize=(20, 10))
                axs1 = axs1.flat

                for i, ax in enumerate(axs1):
                    if i < n_show:
                        ax.imshow(
                            save_target[i].detach().cpu().numpy(),
                            aspect="auto",
                            extent=extent,
                            origin="upper"
                        )

                fig1.savefig(os.path.join(img_folder, f'test_target{epoch}.png'))
                plt.close(fig1)

                # =========================
                # Save output images
                # =========================

                n_show = min(len(save_tar1), 20)

                fig2, axs2 = plt.subplots(nrows=2, ncols=10, figsize=(20, 10))
                axs2 = axs2.flat

                for i, ax in enumerate(axs2):
                    if i < n_show:
                        ax.imshow(
                            save_tar1[i].detach().cpu().numpy(),
                            aspect="auto",
                            extent=extent,
                            origin="upper"
                        )

                fig2.savefig(os.path.join(img_folder, f'test{epoch}.png'))
                plt.close(fig2)

                # =========================
                # Save input images
                # =========================

                n_show = min(len(save_input), 20)

                fig3, axs3 = plt.subplots(nrows=2, ncols=10, figsize=(20, 10))
                axs3 = axs3.flat

                for i, ax in enumerate(axs3):
                    if i < n_show:
                        ax.imshow(
                            save_input[i].detach().cpu().numpy(),
                            aspect="auto",
                            extent=extent,
                            origin="upper"
                        )

                fig3.savefig(os.path.join(img_folder, f'input{epoch}.png'))
                plt.close(fig3)

                # =========================
                # Plot weights
                # =========================

                fig4, axs4 = plt.subplots(nrows=1, ncols=2, figsize=(20, 10))

                weight = model.full_h2h.weight.data.squeeze().cpu()

                wasy = weight[:, :hiddensize * CDinputsize]

                wL = wasy[:, 1::2].T
                wS = weight[:, -hiddensize:].T

                axs4[0].imshow(wL)
                axs4[0].set_title("Asymmetric weights")

                axs4[1].imshow(wS)
                axs4[1].set_title("Symmetric weights")

                fig4.savefig(
                    os.path.join(img_folder, f'weight{epoch}.png')
                )
                plt.close(fig4)

                # =========================
                # Plot connection profiles
                # =========================

                fig5 = plt.figure(figsize=(10, 6), dpi=50)

                meanw = np.zeros(2 * Visualinputsize + 1)
                semw = np.zeros(2 * Visualinputsize + 1)

                for i in range(0, 2 * Visualinputsize + 1):
                    d_ = torch.diagonal(wL, i - Visualinputsize)
                    meanw[i] = torch.mean(d_).item()
                    semw[i] = (torch.std(d_) / math.sqrt(len(d_))).item()

                x = np.arange(0, Visualinputsize * 2 + 1) - Visualinputsize

                plt.fill_between(
                    x,
                    meanw - semw,
                    meanw + semw,
                    color='b',
                    alpha=0.3
                )

                plt.plot(
                    x,
                    meanw,
                    color='b',
                    label='Asymmetric',
                    linewidth=3
                )

                meanw = np.zeros(2 * Visualinputsize + 1)
                semw = np.zeros(2 * Visualinputsize + 1)

                for i in range(0, 2 * Visualinputsize + 1):
                    d_ = torch.diagonal(wS, i - Visualinputsize)
                    meanw[i] = torch.mean(d_).item()
                    semw[i] = (torch.std(d_) / math.sqrt(len(d_))).item()

                plt.fill_between(
                    x,
                    meanw - semw,
                    meanw + semw,
                    color='r',
                    alpha=0.3
                )

                plt.plot(
                    x,
                    meanw,
                    color='r',
                    label='Symmetric',
                    linewidth=3
                )

                plt.xlabel('Preferred-position difference (deg)', fontsize=40)
                plt.ylabel('Connection', fontsize=40)

                plt.xticks(
                    [-50, -25, 0, 25, 50],
                    ['-50', '-25', '0', '25', '50'],
                    fontsize=30
                )

                plt.yticks(fontsize=25)
                plt.legend(fontsize=20)

                fig5.savefig(
                    os.path.join(img_folder, f'connections_epoch{epoch}.png')
                )
                plt.close(fig5)

                print(
                    f'epoch: {epoch + 1}; iter: {k + 1}; '
                    f'train_mse: {loss.item():.5f}; '
                    f'test_mse: {test_loss.item():.5f};'
                )

            # =========================
            # Save checkpoint
            # =========================

            if epoch % eval_interval == 0:

                model_frame = os.path.join(
                    save_folder,
                    'rnn-' + str(input_pattern) + str(epoch) + '.pt'
                )

                torch.save(model.state_dict(), model_frame)

                # Only save these if evaluation has already created them
                if 'stim_' in locals():

                    with open(os.path.join(save_folder, 'input.t'), 'wb') as f:
                        torch.save(stim_.detach().cpu(), f)

                    with open(os.path.join(save_folder, 'target.t'), 'wb') as f:
                        torch.save(target_.detach().cpu(), f)

                    with open(os.path.join(save_folder, 'output.t'), 'wb') as f:
                        torch.save(o1_.detach().cpu(), f)

    # =========================
    # Save MSE history after training
    # =========================

    mse_df = pd.DataFrame({
        'epoch': eval_epochs,
        'train_mse': train_mse_history,
        'test_mse': test_mse_history
    })

    mse_df.to_csv(
        os.path.join(save_folder, 'mse_history.csv'),
        index=False
    )

    print("Training complete.")
    print(f"MSE history saved to: {os.path.join(save_folder, 'mse_history.csv')}")

    plt.figure(figsize=(8, 5))

    plt.plot(eval_epochs, test_mse_history, '-o', label='Test MSE')

    # optional
    plt.plot(eval_epochs, train_mse_history, '-o', label='Train MSE')

    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.yscale('log')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(img_folder, 'mse_over_time.png'))


    plt.figure(figsize=(6,4))
    plt.plot(epoch_history, k_history)
    plt.xlabel('Epoch')
    plt.ylabel('k')
    plt.title('Evolution of suppression gain k')
    plt.tight_layout()
    plt.savefig(os.path.join(img_folder, 'k_over_time.png'))
    plt.close()
