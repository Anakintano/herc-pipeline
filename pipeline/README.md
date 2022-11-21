# Pipeline Scripts

[TOC]

## Installing the notification e-mail service

1. Create an app password for your UK Gmail account 
   [here](https://myaccount.google.com/apppasswords?gar=1).

2. Install the required utilities for sending emails:
   ```bash
   sudo apt update
   sudo apt install ssmtp mailutils
   ```

3. Edit `/etc/ssmtp/ssmtp.conf` with the SMTP relay configuration. Make sure to
   enter your UK Gmail username and app password into the `AuthUser` and 
   `AuthPass` fields:
   ```
   #
   # Config file for sSMTP sendmail
   #
   # The person who gets all mail for userids < 1000
   # Make this empty to disable rewriting.
   root=postmaster
   
   # The place where the mail goes. The actual machine name is required no 
   # MX records are consulted. Commonly mailhosts are named mail.domain.com
   mailhub=smtp.gmail.com:587
   
   AuthUser=USERNAME@g.uky.edu
   AuthPass=APPPASSWORD
   UseTLS=YES
   UseSTARTTLS=YES
   
   # Where will the mail seem to come from?
   #rewriteDomain=
   
   # The full hostname
   hostname=educelab.uky.edu
   
   # Are users allowed to set their own From: address?
   # YES - Allow the user to specify their own From: address
   # NO - Use the system generated From: address
   FromLineOverride=YES
   ```
   
4. Edit `/etc/ssmtp/revaliases` to add a postmaster alias:
   ```
   # sSMTP aliases
   # 
   # Format:	local_account:outgoing_address:mailhub
   #
   # Example: root:your_login@your.domain:mailhub.your.domain[:port]
   # where [:port] is an optional port number that defaults to 25.
   postmaster:ADDRESS@EXAMPLE.COM
   ```

5. Install the user service for sending e-mail:
   ```bash
   mkdir -p ~/.config/systemd/user/
   cp status_email_USER@.service ~/.config/systemd/user/status_email_$USER@.service
   ```
   This will create a service file which includes the name of the current user.
   You can replace `$USER` in the `cp` command with the name of the intended 
   recipient.

6. Customize the new `status_email_$USER@.service` file with the recipient's
   details:
   ```
   [Unit]
   Description=status email for %i to NAME
   
   [Service]
   Type=oneshot
   ExecStart=/usr/local/bin/systemd-email ADDRESS@EXAMPLE.COM %i
   ```

7. Copy the e-mail sender script to a system path:
   ```bash
   sudo cp systemd-email /usr/local/bin
   ```

8. Reload the systemd user services list:
   ```bash
   systemctl --user daemon-reload
   ```

9. Test the service:
   ```bash
   systemctl --user start status_email_$USER@dbus.service
   ```
   The e-mail address listed in `status_email_$USER@.service` should receive an
   e-mail shortly. Notification e-mails can also be found in the Sent folder of 
   the configured Gmail account.

## Installing the rclone backup service file

1. Follow the instructions to 
   [install the notification e-mail service](#installing-the-notification-e-mail-service).

2. Install rclone:
   ```bash
   sudo -v ; curl https://rclone.org/install.sh | sudo bash
   ```
   
3. Configure your systemd user instance to start at boot:
   ```bash
   loginctl enable-linger $USER
   ```

4. Install the rclone backup service and timer:
   ```bash
   cp rclone_backup.* ~/.config/systemd/user/
   ```

5. Customize the `rclone_backup.service` file with your backup job
   configuration:
   ```
   [Unit]
   Description=rclone backup
   OnFailure=status_email_USER@%n.service 
   ...
   [Service]
   #WorkingDirectory=
   ExecStart=rclone copy SRC TGT -v --stats 1m --stats-one-line
   ```
    - `Description`: Short, descriptive job name
    - `OnFailure`: Replace `status_email_USER` with the filename used when
      installing the e-mail service. In the event of failure, `%n` passes the 
      rclone backup service name to the notifier service, which collects and 
      e-mails job logs for the failed service.
    - `WorkingDirectory`: Uncomment and insert a path to change the working
      directory for the service. See the
      [systemd documentation](https://www.freedesktop.org/software/systemd/man/systemd.exec.html#WorkingDirectory=)
      for more information.
    - `ExecStart`: Modify the `rclone` command to suit your purposes. All 
      printed output is logged in the systemd journal and the last 50 lines are 
      e-mailed to the notification user on job failure. In tests, the 
      `-P/--progress` flag doesn't flush to the systemd journal until the 
      process exits. We've found that 
      `--stats 1m --stats-log-level NOTICE --stats-one-line` provides 
      sufficient progress tracking without exploding the log file during 
      long-running transfers. See [Complex rclone jobs](#complex-rclone-jobs)
      for information on how to run more complicated backup scripts. 

6. Reload the systemd user services list:
   ```bash
   systemctl --user daemon-reload
   ```
   
7. Enable the backup timer on the next boot:
   ```bash
   systemctl --user enable rclone_backup.timer
   ```

8. Start the backup timer and the corresponding backup job now:
   ```bash
   systemctl --user start rclone_backup.timer
   ```

9. Verify the timer and service status:
   ```bash
   systemctl --user status rclone_backup.timer rclone_backup.service
   ```

### Complex rclone jobs

In some cases, your rclone backup job may need to be more complicated than 
simply running a single rclone command. For example, you may want to run 
multiple rclone commands in sequence or avoid starting rclone altogether if the 
using a significant number of resources. In these circumstances, edit the 
`ExecStart` value in `rclone_backup.service` to be the absolute path of a 
script or executable which runs your desired commands. We provide the 
[rclone_complex](rclone_complex) script as a starting point.


### Interrupting the rclone_backup.service
To minimize the time spent performing backups, the default 
`rclone_backup.service` file is aggressive about using all available system 
resources . This can lead to performance issues when you need to also run 
`rclone` for other transfers on the host system (e.g. when using the 
[CopyTool](../copy_tool) utility). The following sections describe how to 
manually stop the backup service depending on whether it's running in the 
current user account or in a separate account.


#### Same user account
When running `CopyTool` or `rclone` using the same user account which runs the 
backup service, a running backup can be stopped using `systemctl`:

```bash
systemctl --user stop rclone_backup.service
```

This will cancel the currently running job, **but other jobs will still be 
triggered by the backup timer**. To prevent other backup jobs from being 
scheduled, you must also stop the backup timer:

```bash
systemctl --user stop rclone_backup.timer
```

Note that the provided [rclone_complex](rclone_complex) script will 
automatically exit if an instance of `rclone` is already running on the system. 
In this circumstance, it is generally safe to leave the timer running. To make 
sure the backup job doesn't restart, first start the second `rclone` process and 
then run `systemctl --user stop rclone_backup.service`. Since the timer is 
still running, the backup service will automatically resume on the first timer 
event after all other `rclone` instances exit.


#### Separate user account
The backup service must be stopped by the user account which is running the 
service. However, all system administrators can stop the service using superuser
privileges. See the [service helper scripts](backup-helpers/) for an example of 
how to accomplish this. Note that these scripts can be used with the `CopyTool` 
prescript feature in order to stop the backup service before starting the copy 
queue.


## Installing the automatic shutdown service

1. Install the systemd poweroff timer:
   ```bash
   sudo cp systemd-poweroff.timer /etc/systemd/system/
   ```
   
2. Edit the`OnCalendar` line in `/etc/systemd/system/systemd-poweroff.timer` to 
   reflect the desired daily shutdown time (and timezone):
   ```
   OnCalendar=15:10 Europe/Rome
   ```
   
3. Reload the systemd services list:
   ```bash
   sudo systemctl daemon-reload
   ```
   
4. Enable and start the timer:
   ```bash
   sudo systemctl enable systemd-poweroff.timer
   sudo systemctl start systemd-poweroff.timer
   ```