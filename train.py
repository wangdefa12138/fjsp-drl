import copy
import json
import os
import random
import time
from collections import deque

import numpy as np
import pandas as pd
import torch

import PPO_model
from env.case_generator import CaseGenerator
from env.fjsp_env import FJSPEnv
from validate import get_validate_env, validate


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def build_visdom(train_paras):
    if not train_paras["viz"]:
        return None
    try:
        from visdom import Visdom
    except ImportError as exc:
        raise RuntimeError(
            "Visdom visualization is enabled in config.json, but visdom is not installed. "
            "Install it with `pip install visdom` or set train_paras.viz to false."
        ) from exc
    return Visdom(env=train_paras["viz_name"])


def flush_training_curves(writer_ave, writer_100, save_steps, valid_results, valid_results_100, valid_batch_size):
    header = pd.DataFrame(save_steps, columns=["iterations"])
    header.to_excel(writer_ave, sheet_name="Sheet1", index=False)
    if valid_results:
        ave_data = pd.DataFrame(np.array(valid_results), columns=["res"])
        ave_data.to_excel(writer_ave, sheet_name="Sheet1", index=False, startcol=1)
    writer_ave._save()

    header.to_excel(writer_100, sheet_name="Sheet1", index=False)
    if valid_results_100:
        columns = [i_col for i_col in range(valid_batch_size)]
        detail_data = pd.DataFrame(
            np.array(torch.stack(valid_results_100, dim=0).to("cpu")),
            columns=columns,
        )
        detail_data.to_excel(writer_100, sheet_name="Sheet1", index=False, startcol=1)
    writer_100._save()


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.set_default_tensor_type("torch.cuda.FloatTensor")
    else:
        torch.set_default_tensor_type("torch.FloatTensor")
    print("PyTorch device: ", device.type)
    torch.set_printoptions(
        precision=None,
        threshold=np.inf,
        edgeitems=None,
        linewidth=None,
        profile=None,
        sci_mode=False,
    )

    with open("./config.json", "r") as load_f:
        load_dict = json.load(load_f)
    env_paras = load_dict["env_paras"]
    model_paras = load_dict["model_paras"]
    train_paras = load_dict["train_paras"]
    env_paras["device"] = device
    model_paras["device"] = device
    env_valid_paras = copy.deepcopy(env_paras)
    env_valid_paras["batch_size"] = env_paras["valid_batch_size"]
    model_paras["actor_in_dim"] = model_paras["out_size_ma"] * 2 + model_paras["out_size_ope"] * 2
    model_paras["critic_in_dim"] = model_paras["out_size_ma"] + model_paras["out_size_ope"]

    num_jobs = env_paras["num_jobs"]
    num_mas = env_paras["num_mas"]
    opes_per_job_min = int(num_mas * 0.8)
    opes_per_job_max = int(num_mas * 1.2)

    memories = PPO_model.Memory()
    model = PPO_model.PPO(model_paras, train_paras, num_envs=env_paras["batch_size"])
    env_valid = get_validate_env(env_valid_paras)
    maxlen = 1
    best_models = deque()
    makespan_best = float("inf")

    is_viz = train_paras["viz"]
    viz = build_visdom(train_paras)

    str_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
    save_path = "./save/train_{0}".format(str_time)
    os.makedirs(save_path)
    writer_ave = pd.ExcelWriter("{0}/training_ave_{1}.xlsx".format(save_path, str_time))
    writer_100 = pd.ExcelWriter("{0}/training_100_{1}.xlsx".format(save_path, str_time))
    valid_results = []
    valid_results_100 = []
    save_steps = np.arange(
        train_paras["save_timestep"],
        train_paras["max_iterations"] + 1,
        train_paras["save_timestep"],
    )
    pd.DataFrame(save_steps, columns=["iterations"]).to_excel(writer_ave, sheet_name="Sheet1", index=False)
    pd.DataFrame(save_steps, columns=["iterations"]).to_excel(writer_100, sheet_name="Sheet1", index=False)

    start_time = time.time()
    env = None
    try:
        for i in range(1, train_paras["max_iterations"] + 1):
            if (i - 1) % train_paras["parallel_iter"] == 0:
                nums_ope = [random.randint(opes_per_job_min, opes_per_job_max) for _ in range(num_jobs)]
                case = CaseGenerator(
                    num_jobs,
                    num_mas,
                    opes_per_job_min,
                    opes_per_job_max,
                    nums_ope=nums_ope,
                )
                env = FJSPEnv(case=case, env_paras=env_paras)
                print("num_job: ", num_jobs, "\tnum_mas: ", num_mas, "\tnum_opes: ", sum(nums_ope))

            state = env.state
            done = False
            dones = env.done_batch
            last_time = time.time()

            while ~done:
                with torch.no_grad():
                    actions = model.policy_old.act(state, memories, dones)
                state, rewards, dones = env.step(actions)
                done = dones.all()
                memories.rewards.append(rewards)
                memories.is_terminals.append(dones)
            print("spend_time: ", time.time() - last_time)

            gantt_result = env.validate_gantt()[0]
            if not gantt_result:
                print("Scheduling Error锛侊紒锛侊紒锛侊紒")
            env.reset()

            if i % train_paras["update_timestep"] == 0:
                loss, reward = model.update(memories, env_paras, train_paras)
                print("reward: ", "%.3f" % reward, "; loss: ", "%.3f" % loss)
                memories.clear_memory()
                if is_viz:
                    viz.line(
                        X=np.array([i]),
                        Y=np.array([reward]),
                        win="window{}".format(0),
                        update="append",
                        opts=dict(title="reward of envs"),
                    )
                    viz.line(
                        X=np.array([i]),
                        Y=np.array([loss]),
                        win="window{}".format(1),
                        update="append",
                        opts=dict(title="loss of envs"),
                    )

            if i % train_paras["save_timestep"] == 0:
                print("\nStart validating")
                vali_result, vali_result_100 = validate(env_valid_paras, env_valid, model.policy_old)
                valid_results.append(vali_result.item())
                valid_results_100.append(vali_result_100)

                if vali_result < makespan_best:
                    makespan_best = vali_result
                    if len(best_models) == maxlen:
                        delete_file = best_models.popleft()
                        os.remove(delete_file)
                    save_file = "{0}/save_best_{1}_{2}_{3}.pt".format(save_path, num_jobs, num_mas, i)
                    best_models.append(save_file)
                    torch.save(model.policy.state_dict(), save_file)

                flush_training_curves(
                    writer_ave,
                    writer_100,
                    save_steps,
                    valid_results,
                    valid_results_100,
                    env_paras["valid_batch_size"],
                )

                if is_viz:
                    viz.line(
                        X=np.array([i]),
                        Y=np.array([vali_result.item()]),
                        win="window{}".format(2),
                        update="append",
                        opts=dict(title="makespan of valid"),
                    )
    finally:
        flush_training_curves(
            writer_ave,
            writer_100,
            save_steps,
            valid_results,
            valid_results_100,
            env_paras["valid_batch_size"],
        )

    print("total_time: ", time.time() - start_time)


if __name__ == "__main__":
    main()
