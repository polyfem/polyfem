#include "par_for.hpp"

#include <algorithm>
#include <exception>
#include <vector>

namespace polyfem
{
	namespace utils
	{
		void par_for(const int size, const std::function<void(int, int, int)> &func)
		{
#ifdef POLYFEM_WITH_CPP_THREADS
			const size_t n_threads = get_n_threads();
			if (n_threads == 1)
				func(0, size, /*thread_id=*/0); // actually the full for loop
			else
			{
				std::vector<std::thread> threads(n_threads);
				// An exception must not leave its thread: rethrow the first one below, like TBB.
				std::vector<std::exception_ptr> exceptions(n_threads);

				for (size_t t = 0; t < n_threads; t++)
				{
					threads[t] = std::thread([&, t] {
						ScopedThreadLimit limit(n_threads);
						try
						{
							// size_t: t * size can be larger than an int
							func(int(t * size / n_threads), int((t + 1) * size / n_threads), int(t));
						}
						catch (...)
						{
							exceptions[t] = std::current_exception();
						}
#ifdef EIGEN_USE_MKL_ALL
						// MKL keeps buffers per thread; on Windows they outlive the thread unless released here
						mkl_thread_free_buffers();
#endif
					});
				}
				std::for_each(threads.begin(), threads.end(), [](std::thread &x) { x.join(); });

				for (const std::exception_ptr &exception : exceptions)
					if (exception)
						std::rethrow_exception(exception);
			}
#endif
		}
	} // namespace utils
} // namespace polyfem
