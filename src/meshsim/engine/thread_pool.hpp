#pragma once

#include <vector>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <atomic>
#include <chrono>
#include <future>

namespace meshsim {

class ThreadPool {
public:
    explicit ThreadPool(size_t num_threads) : active_tasks_(0), stop_(false) {
        workers_.reserve(num_threads);
        for (size_t i = 0; i < num_threads; ++i) {
            workers_.emplace_back([this] {
                while (true) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lock(queue_mutex_);
                        condition_.wait(lock, [this] {
                            return stop_ || !tasks_.empty();
                        });

                        if (stop_ && tasks_.empty()) {
                            return;
                        }

                        task = std::move(tasks_.front());
                        tasks_.pop();
                        active_tasks_.fetch_add(1, std::memory_order_relaxed);
                    }
                    task();

                    // Decrement active tasks and notify if idle
                    if (active_tasks_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lock(idle_mutex_);
                        idle_condition_.notify_all();
                    }
                }
            });
        }
    }

    ~ThreadPool() {
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            stop_ = true;
        }
        condition_.notify_all();
        for (std::thread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    // Submit a task to the pool
    template<typename F>
    void submit(F&& task) {
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            tasks_.emplace(std::forward<F>(task));
        }
        condition_.notify_one();
    }

    // Get number of threads
    size_t size() const {
        return workers_.size();
    }

    // Get number of pending tasks
    size_t pendingTasks() const {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        return tasks_.size();
    }

    // Get number of active tasks
    size_t activeTasks() const {
        return active_tasks_.load(std::memory_order_relaxed);
    }

    // Check if pool is idle (no pending or active tasks)
    bool isIdle() const {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        return tasks_.empty() && active_tasks_.load(std::memory_order_relaxed) == 0;
    }

    // Wait for all tasks to complete (blocking with condition variable)
    void waitIdle() {
        std::unique_lock<std::mutex> lock(idle_mutex_);
        idle_condition_.wait(lock, [this] {
            return isIdle();
        });
    }

    // Wait for all tasks with timeout, returns true if idle
    template<typename Rep, typename Period>
    bool waitIdleFor(const std::chrono::duration<Rep, Period>& timeout) {
        std::unique_lock<std::mutex> lock(idle_mutex_);
        return idle_condition_.wait_for(lock, timeout, [this] {
            return isIdle();
        });
    }

private:
    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;
    mutable std::mutex queue_mutex_;
    std::condition_variable condition_;

    // For idle waiting
    std::mutex idle_mutex_;
    std::condition_variable idle_condition_;
    std::atomic<size_t> active_tasks_;

    bool stop_;
};

} // namespace meshsim
